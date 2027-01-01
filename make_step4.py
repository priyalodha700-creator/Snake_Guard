from pathlib import Path

CODE = '''"""EXPERIMENTAL: hiss jaisi awaaz ka shak. Saanp ki pehchaan nahi."""
import numpy as np

from src.common.config import get_logger, load_config

log = get_logger("audio")


def features(audio: np.ndarray, rate: int) -> dict[str, float]:
    """Loudness, high-frequency hissa aur spectral flatness."""
    audio = audio.astype(np.float32).ravel()
    power = np.abs(np.fft.rfft(audio)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(len(audio), 1 / rate)
    high = power[freqs >= 3000]
    return {"rms": float(np.sqrt(np.mean(audio ** 2))),
            "high_ratio": float(high.sum() / power.sum()),
            "flatness": float(np.exp(np.mean(np.log(high))) / np.mean(high))}


def is_suspicious(audio: np.ndarray | None, cfg: dict) -> bool | None:
    """True/False, ya None agar audio khaali ya bahut dheema ho."""
    a = cfg["audio"]
    if audio is None or len(audio) < a["sample_rate"] // 2:
        return None
    f = features(audio, a["sample_rate"])
    log.info("rms=%.4f high=%.2f flat=%.2f", f["rms"], f["high_ratio"], f["flatness"])
    if f["rms"] < a.get("min_rms", 0.01):
        return None
    return (f["high_ratio"] >= a.get("min_high_ratio", 0.5)
            and f["flatness"] >= a.get("min_flatness", 0.3))


def record(cfg: dict, seconds: float = 3.0) -> np.ndarray | None:
    """Mic se record karo. Mic na ho to None."""
    try:
        import sounddevice as sd
        rate = cfg["audio"]["sample_rate"]
        data = sd.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="float32")
        sd.wait()
        return data.ravel()
    except Exception as error:
        log.warning("Mic nahi chala: %s", error)
        return None


if __name__ == "__main__":
    cfg = load_config()
    input("Enter dabao, phir 3 second awaaz karo...")
    print("Suspicious:", is_suspicious(record(cfg), cfg))
'''

Path("src/audio/listener.py").write_text(CODE, encoding="utf-8")
config = Path("config/config.yaml")
text = config.read_text(encoding="utf-8")
if "min_rms" not in text:
    text = text.rstrip() + "\n  min_rms: 0.01\n  min_high_ratio: 0.5\n  min_flatness: 0.3\n"
    config.write_text(text, encoding="utf-8")
print("Step 4 ban gaya")