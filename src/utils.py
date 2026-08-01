import logging
from pathlib import Path


def ensure_dir(path):
    """Ensure that a directory exists."""
    Path(path).mkdir(parents=True, exist_ok=True)


def configure_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
