import json
import os
from pathlib import Path
from typing import Any, Dict, List

import requests
import streamlit as st

API_URL = os.getenv('API_URL', 'http://localhost:8000')
ROOT_DIR = Path(__file__).resolve().parent.parent
METADATA_PATH = Path(os.getenv('FEATURE_METADATA_PATH', ROOT_DIR / 'data' / 'features' / 'feature_metadata.json'))


def load_metadata() -> Dict[str, Any]:
    if METADATA_PATH.exists():
        with open(METADATA_PATH, 'r', encoding='utf-8') as handler:
            return json.load(handler)
    response = requests.get(f'{API_URL}/metadata', timeout=5)
    response.raise_for_status()
    return response.json()


def build_field_label(column_name: str) -> str:
    return column_name.replace('_', ' ').replace('Average of', 'Avg of')


def split_features(columns: List[str], categorical: List[str]) -> Dict[str, List[str]]:
    core = [
        'patient_race',
        'payer_type',
        'patient_zip3',
        'Region',
        'patient_age',
        'breast_cancer_diagnosis_code',
        'breast_cancer_diagnosis_desc',
        'metastatic_cancer_diagnosis_code',
        'poverty',
        'commute_time',
    ]
    workflow = {'core': [], 'advanced': []}
    for col in columns:
        if col in core:
            workflow['core'].append(col)
        else:
            workflow['advanced'].append(col)
    return workflow


def create_input_fields(feature_columns: List[str], categorical_columns: List[str]) -> Dict[str, Any]:
    inputs: Dict[str, Any] = {}
    grouped = split_features(feature_columns, categorical_columns)

    st.header('Patient feature input')
    with st.form('patient_form'):
        with st.expander('Core patient and clinical features', expanded=True):
            for col in grouped['core']:
                if col in categorical_columns:
                    inputs[col] = st.text_input(build_field_label(col), value='')
                else:
                    inputs[col] = st.number_input(build_field_label(col), value=0.0)

        with st.expander('Advanced population and socioeconomic features', expanded=False):
            for col in grouped['advanced']:
                if col in categorical_columns:
                    inputs[col] = st.text_input(build_field_label(col), value='')
                else:
                    inputs[col] = st.number_input(build_field_label(col), value=0.0)

        confidence = st.slider('Confidence interval level', min_value=0.5, max_value=0.99, value=0.9, step=0.01)
        top_n = st.slider('Top contributing factors', min_value=1, max_value=10, value=5)
        submit = st.form_submit_button('Predict delay and fairness')

    return inputs, confidence, top_n, submit


def main() -> None:
    st.set_page_config(page_title='CancerEquity Clinical Decision Support', layout='wide')
    st.title('CancerEquity Clinical Decision Support')
    st.markdown(
        'This clinician-facing interface submits patient features to the CancerEquity prediction API and returns a delay range, fairness summary, and top contributing factors.'
    )

    api_url = st.text_input('API URL', value=API_URL)
    try:
        metadata = load_metadata()
    except Exception as exc:
        st.error(f'Unable to load feature metadata: {exc}')
        return

    patient_data, confidence, top_n, submit = create_input_fields(
        metadata.get('feature_columns', []),
        metadata.get('categorical_columns', []),
    )

    if submit:
        if any(value == '' for key, value in patient_data.items() if key in metadata.get('categorical_columns', [])):
            st.warning('Please fill all categorical fields before submitting.')
        else:
            try:
                response = requests.post(
                    f'{api_url}/predict',
                    params={'confidence': confidence, 'top_n': top_n, 'include_fairness': True, 'include_contributions': True},
                    json=patient_data,
                    timeout=10,
                )
                response.raise_for_status()
                result = response.json()
                st.success('Prediction complete')
                with st.expander('Prediction result', expanded=True):
                    st.metric('Predicted diagnosis delay', f"{result['prediction']:.2f} days")
                    if result.get('prediction_interval'):
                        interval = result['prediction_interval']
                        st.write(f"Range ({interval['confidence']*100:.0f}%): {interval['lower_bound']:.1f} - {interval['upper_bound']:.1f} days")
                if result.get('top_contributing_factors'):
                    st.subheader('Top contributing factors')
                    st.table(result['top_contributing_factors'])
                if result.get('fairness_metrics'):
                    st.subheader('Fairness summary')
                    st.json(result['fairness_metrics'])
            except Exception as exc:
                st.error(f'Prediction request failed: {exc}')

if __name__ == '__main__':
    main()
