"""Optional YOLO detector. Weights na hon to poori photo use hoti hai."""
from PIL import Image

from src.common.config import ROOT, get_logger

log = get_logger("detector")


class Detector:
    def __init__(self, cfg: dict) -> None:
        self.model = None
        path = ROOT / cfg["paths"]["detector_model"]
        if not path.exists():
            log.info("Detector weights nahi hain, poori photo use hogi")
            return
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(path))
        except Exception as error:
            log.warning("Detector load nahi hua: %s", error)

    def crop(self, image: Image.Image) -> Image.Image:
        """Sabse confident box kaato, warna wahi photo lautao."""
        if self.model is None:
            return image
        boxes = self.model(image, verbose=False)[0].boxes
        if len(boxes) == 0:
            return image
        best = int(boxes.conf.argmax())
        return image.crop(tuple(int(v) for v in boxes.xyxy[best].tolist()))
