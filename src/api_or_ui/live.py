"""Live monitor: python -m src.api_or_ui.live   (q = quit, r = record on/off)"""
import subprocess
import sys
import time

import cv2
from PIL import Image

from src.common.config import ROOT, get_logger, load_config
from src.fusion.triage import decide, load_groups
from src.vision.classifier import Vision

log = get_logger("live")
COLORS = {"HIGH": (40, 40, 220), "UNKNOWN": (122, 110, 84),
          "MODERATE": (0, 170, 230), "LOW": (60, 160, 60)}


def main() -> int:
    cfg, groups = load_config(), load_groups()
    vision = Vision(cfg)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        log.error("Webcam nahi mila")
        return 1
    rec_dir = ROOT / "data" / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    n, streak, last_risk = 0, 0, ""
    banner, color = "Scanning...", (90, 90, 90)
    last_alert: dict[str, float] = {}
    while True:
        ok, frame = cap.read()
        if not ok:
            log.error("Frame nahi mila")
            break
        if n % 10 == 0:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            seen = vision.analyse(image)
            result = decide(seen, cfg, groups)
            if seen.status == "ok":
                streak = streak + 1 if result.risk == last_risk else 1
                last_risk = result.risk
                banner = result.risk + " | " + (result.species or "unidentified")
                color = COLORS[result.risk]
                due = time.time() - last_alert.get(result.risk, 0) > 20
                if streak >= 3 and due:
                    last_alert[result.risk] = time.time()
                    subprocess.Popen([sys.executable, str(ROOT / "alert.py"), result.risk],
                                     cwd=str(ROOT))
            else:
                streak, last_risk = 0, ""
                banner, color = "Scanning... (" + seen.status + ")", (90, 90, 90)
        n += 1
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), color, -1)
        cv2.putText(frame, banner, (15, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
        if writer is not None:
            cv2.circle(frame, (frame.shape[1] - 30, 25), 9, (0, 0, 255), -1)
            writer.write(frame)
        cv2.imshow("Snake Live Monitor (q = quit, r = record)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            if writer is None:
                name = rec_dir / ("rec_" + str(int(time.time())) + ".avi")
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(name), cv2.VideoWriter_fourcc(*"MJPG"),
                                         20, (width, height))
                log.info("Recording shuru: %s", name)
            else:
                writer.release()
                writer = None
                log.info("Recording band")
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())