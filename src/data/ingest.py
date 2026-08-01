import argparse
import logging
from pathlib import Path

import pandas as pd

try:
    from src.utils import configure_logging, ensure_dir
except ImportError:
    from utils import configure_logging, ensure_dir

logger = logging.getLogger(__name__)


def ingest_raw_data(train_source, test_source, template_source, output_dir):
    """Copy raw CSV inputs into a tracked raw data directory."""
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    sources = {
        "train.csv": Path(train_source),
        "test.csv": Path(test_source),
        "solution_template.csv": Path(template_source),
    }

    for output_name, source_path in sources.items():
        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")

        destination = output_dir / output_name
        df = pd.read_csv(source_path)
        df.to_csv(destination, index=False)
        logger.info("Ingested %s -> %s", source_path, destination)

    return {name: output_dir / name for name in sources}


def parse_args():
    parser = argparse.ArgumentParser(description="Ingest raw dataset files into data/raw")
    parser.add_argument("--train-source", required=True, help="Path to the raw train CSV")
    parser.add_argument("--test-source", required=True, help="Path to the raw test CSV")
    parser.add_argument("--template-source", required=True, help="Path to the raw submission template CSV")
    parser.add_argument("--output-dir", default="data/raw", help="Directory to write ingested raw data")
    return parser.parse_args()


def main():
    args = parse_args()
    configure_logging()
    ingest_raw_data(args.train_source, args.test_source, args.template_source, args.output_dir)


if __name__ == "__main__":
    main()
