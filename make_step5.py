from pathlib import Path

CLI = '''"""Command line: python -m src.api_or_ui.cli photo.jpg"""
import argparse
import json
import sys
from dataclasses import asdict

from PIL import Image, ImageOps

from src.common.config import get_logger, load_config
from src.fusion.triage import decide, load_groups
from src.vision.classifier import Vision

log = get_logger("cli")


def main() -> int:
    parser = argparse.ArgumentParser(description="Snake risk triage (offline)")
    parser.add_argument("image", help="photo ka path")
    parser.add_argument("--json", action="store_true", help="JSON output")
    args = parser.parse_args()
    try:
        image = ImageOps.exif_transpose(Image.open(args.image))
    except Exception as error:
        log.error("Photo nahi khuli: %s", error)
        return 1
    cfg = load_config()
    result = decide(Vision(cfg).analyse(image), cfg, load_groups())
    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(f"RISK: {result.risk}")
        print(f"Wajah: {result.reason}")
        if result.species:
            print(f"Andaaza: {result.species}")
        print(f"Siren: {result.alert}")
        print(result.disclaimer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

Path("src/api_or_ui/cli.py").write_text(CLI, encoding="utf-8")
print("Step 5 ban gaya")