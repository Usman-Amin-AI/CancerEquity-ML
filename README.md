# CancerEquity ML: Modular Pipeline, Fairness, and AutoML Explainability

This repository contains a modular pipeline for the WiDS 2024 Metastatic Diagnosis Delay Prediction project, including DVC orchestration, AIF360 fairness evaluation, FLAML/SHAP AutoML explainability, and conformal uncertainty quantification.

Pipeline stages:
- `ingest`: copy raw data into `data/raw`
- `preprocess`: clean and impute training and test datasets into `data/processed`
- `feature_engineer`: build feature matrices and encode categorical columns into `data/features`
- `train`: train the ensemble stacking model and serialize the final model into `models`
- `fairness`: train a reweighed fairness-aware model using AIF360 and record race/socioeconomic fairness metrics into `models/fairness_metrics.json`
- `automl`: run a FLAML baseline on the engineered features and save predictions to `models/automl_test_preds.csv`
- `explain`: generate SHAP explainability reports from the AutoML baseline model into `reports`
- `geospatial`: aggregate zip3-level prediction and outcome disparities, optionally exporting GeoJSON maps for geospatial review
- `causal`: run DoWhy causal discovery on engineered features and save a causal summary report
- `conformal`: calibrate model predictions into prediction intervals and write interval reports to `reports`
- `evaluate`: generate a Kaggle submission file from the stacked prediction outputs into `reports`
- Clinical decision support service: the FastAPI service in `src/api.py` exposes the best stacking model for real-time clinician inference, uncertainty ranges, and fairness metadata

Usage:
1. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
   The fairness-aware stage requires IBM AI Fairness 360 (AIF360), which is included in `requirements.txt`.
2. Execute the pipeline by running one stage at a time. GeoPandas and DoWhy are optional for the geospatial and causal stages, respectively:
   ```bash
   python src/pipeline.py ingest --train-source /path/to/train.csv --test-source /path/to/test.csv --template-source /path/to/solution_template.csv
   python src/pipeline.py preprocess
   python src/pipeline.py feature_engineer
   python src/pipeline.py train
   python src/pipeline.py fairness
   python src/pipeline.py automl
   python src/pipeline.py explain
   python src/pipeline.py geospatial
   python src/pipeline.py causal
   python src/pipeline.py conformal
   python src/pipeline.py evaluate

   # To generate a submission from the fairness-aware model instead of the baseline model:
   python src/pipeline.py evaluate --predictions-path models/fair_test_preds_combined.csv

   # To generate a submission from the AutoML baseline instead of the stacked baseline:
   python src/pipeline.py evaluate --predictions-path models/automl_test_preds.csv
   ```
3. Or run the full pipeline end to end:
   ```bash
   python src/pipeline.py run --train-source /path/to/train.csv --test-source /path/to/test.csv --template-source /path/to/solution_template.csv
   ```

DVC integration:
- Pipeline configuration is stored in `dvc.yaml`
- A `params.yaml` file contains dataset paths and training parameters

Clinical decision support API:
- Build and serve the trained stacking model with FastAPI from `src/api.py`
- The Streamlit frontend in `src/streamlit_app.py` posts patient inputs to the API and renders predicted delay ranges, fairness summaries, and contributing factors
- Run the API locally with:
  ```bash
  python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
  ```
- Run the Streamlit frontend locally with:
  ```bash
  streamlit run src/streamlit_app.py
  ```
- Or start the full containerized deployment with:
  ```bash
  docker-compose up --build
  ```

Testing:
- Run the unit tests with:
  ```bash
  python -m unittest discover -s tests
  ```
