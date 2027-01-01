import statistics
import time

from PIL import Image

from src.common.config import ROOT, load_config
from src.vision.classifier import Vision

cfg = load_config()
vision = Vision(cfg)
img = Image.open(r"C:\Users\Sonud\Downloads\large.jpeg").convert("RGB")
vision.analyse(img)  # warm-up

times = []
for _ in range(50):
    start = time.perf_counter()
    vision.analyse(img)
    times.append((time.perf_counter() - start) * 1000)

print("Device:", cfg["device"])
print("Median latency: %.0f ms per photo" % statistics.median(times))
print("95th percentile: %.0f ms" % sorted(times)[int(0.95 * len(times)) - 1])
for key in ("species_model", "gate_model"):
    path = ROOT / cfg["paths"][key]
    print(key, "size: %.1f MB" % (path.stat().st_size / 1e6))