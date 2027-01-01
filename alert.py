import sys
import time
import winsound
from pathlib import Path

level = sys.argv[1] if len(sys.argv) > 1 else "HIGH"
here = Path(__file__).parent

if level == "HIGH":
    for _ in range(8):
        winsound.Beep(1500, 400)
        winsound.Beep(900, 400)
elif level == "UNKNOWN":
    winsound.Beep(1000, 300)
elif level == "MODERATE":
    winsound.Beep(800, 500)
else:
    for freq in (600, 800, 1000):
        winsound.Beep(freq, 200)

time.sleep(0.3)
voice = here / ("voice_" + level + ".wav")
if voice.exists():
    winsound.PlaySound(str(voice), winsound.SND_FILENAME)