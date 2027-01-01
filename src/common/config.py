"""Config aur logging, poore project ke liye ek jagah."""
import logging
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def get_logger(name: str, log_file: str = "logs/app.log") -> logging.Logger:
    """Screen aur file dono me likhne wala logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        path = ROOT / log_file
        path.parent.mkdir(parents=True, exist_ok=True)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def resolve_device(wanted: str) -> str:
    """cuda maanga ho par na mile to cpu."""
    if wanted == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
        get_logger("config").warning("cuda nahi mila, cpu use hoga")
    return "cpu"


def load_config(path: Path = ROOT / "config" / "config.yaml") -> dict[str, Any]:
    """YAML padho, zaroori hisse check karo."""
    if not path.exists():
        raise FileNotFoundError(f"Config file nahi mili: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = {"device", "paths", "thresholds", "audio"} - set(cfg)
    if missing:
        raise ValueError(f"Config me ye nahi hai: {missing}")
    cfg["device"] = resolve_device(cfg["device"])
    return cfg


if __name__ == "__main__":
    config = load_config()
    log = get_logger("config")
    log.info("Device: %s", config["device"])
    for key in ("species_model", "gate_model", "detector_model"):
        found = (ROOT / config["paths"][key]).exists()
        log.info("%s: %s", key, "mil gaya" if found else "NAHI mila")
