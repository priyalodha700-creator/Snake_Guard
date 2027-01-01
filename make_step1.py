from pathlib import Path

FOLDERS = ["config", "data", "models", "logs", "tests", "src/common", "src/vision",
           "src/audio", "src/fusion", "src/api_or_ui", "src/eval"]

CONFIG = """device: cpu            # cpu ya cuda
paths:
  species_model: models/species_baseline.pt
  gate_model: models/gate.pt
  detector_model: models/snake_yolo.pt   # abhi nahi hai, optional
  log_file: logs/app.log
thresholds:
  gate_no_snake: 0.2      # isse kam ho tabhi "saanp nahi"
  min_confidence: 0.6
  top3_danger: 0.15
  min_sharpness: 93
  min_brightness: 52
  low_confidence: 0.9
  low_max_venom: 0.05
audio:
  enabled: false
  sample_rate: 16000
"""

LOADER = '''"""Config aur logging, poore project ke liye ek jagah."""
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
'''

for folder in FOLDERS:
    Path(folder).mkdir(parents=True, exist_ok=True)
    if folder.startswith("src"):
        Path(folder, "__init__.py").touch()
Path("src/__init__.py").touch()
Path("config/config.yaml").write_text(CONFIG, encoding="utf-8")
Path("src/common/config.py").write_text(LOADER, encoding="utf-8")
print("Step 1 ban gaya")