from pathlib import Path

DETECTOR = '''"""Optional YOLO detector. Weights na hon to poori photo use hoti hai."""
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
'''

CLASSIFIER = '''"""Quality check, gatekeeper aur species classifier."""
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import models, transforms

from src.common.config import ROOT, get_logger, load_config
from src.vision.detector import Detector

log = get_logger("vision")
TF = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


@dataclass
class VisionResult:
    status: str  # ok, blurry, dark, no_snake, model_missing
    probs: dict[str, float] = field(default_factory=dict)
    snake_prob: float | None = None


def _mobilenet(classes: int, state: dict, device: str) -> torch.nn.Module:
    net = models.mobilenet_v2(weights=None)
    net.classifier[1] = torch.nn.Linear(net.last_channel, classes)
    net.load_state_dict(state)
    return net.to(device).eval()


class Vision:
    def __init__(self, cfg: dict) -> None:
        self.cfg, self.device = cfg, cfg["device"]
        self.species = self.gate = None
        self.detector = Detector(cfg)
        try:
            ck = torch.load(ROOT / cfg["paths"]["species_model"], map_location=self.device)
            self.classes, self.temp = ck["classes"], ck.get("temperature", 1.0)
            self.species = _mobilenet(len(self.classes), ck["state_dict"], self.device)
        except Exception as error:
            log.error("Species model load nahi hua: %s", error)
        try:
            state = torch.load(ROOT / cfg["paths"]["gate_model"], map_location=self.device)
            self.gate = _mobilenet(2, state, self.device)
        except Exception as error:
            log.warning("Gate model nahi hai, gate check band: %s", error)

    def analyse(self, image: Image.Image) -> VisionResult:
        t = self.cfg["thresholds"]
        image = image.convert("RGB")
        gray = np.array(image.convert("L").resize((512, 512)))
        if gray.mean() < t["min_brightness"]:
            return VisionResult("dark")
        if cv2.Laplacian(gray, cv2.CV_64F).var() < t["min_sharpness"]:
            return VisionResult("blurry")
        if self.species is None:
            return VisionResult("model_missing")
        x = TF(self.detector.crop(image)).unsqueeze(0).to(self.device)
        snake = None
        with torch.no_grad():
            if self.gate is not None:
                snake = self.gate(TF(image).unsqueeze(0).to(self.device)).softmax(1)[0, 1].item()
                if snake < t["gate_no_snake"]:
                    return VisionResult("no_snake", snake_prob=snake)
            p = (self.species(x) / self.temp).softmax(1)[0]
        return VisionResult("ok", dict(zip(self.classes, p.tolist())), snake)


if __name__ == "__main__":
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(title="Photo chuno")
    if path:
        result = Vision(load_config()).analyse(ImageOps.exif_transpose(Image.open(path)))
        top = sorted(result.probs.items(), key=lambda x: x[1], reverse=True)[:3]
        print("Status:", result.status)
        print("Saanp ki sambhavna:", result.snake_prob)
        for name, prob in top:
            print(f"  {name}: {prob:.0%}")
'''

Path("src/vision/detector.py").write_text(DETECTOR, encoding="utf-8")
Path("src/vision/classifier.py").write_text(CLASSIFIER, encoding="utf-8")
print("Step 2 ban gaya")