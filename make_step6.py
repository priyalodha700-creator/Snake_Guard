from pathlib import Path

UI = '''"""Streamlit UI: streamlit run src/api_or_ui/ui.py"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import streamlit as st
from PIL import Image, ImageOps

from src.common.config import load_config
from src.fusion.triage import decide, load_groups
from src.vision.classifier import Vision


@st.cache_resource
def load():
    cfg = load_config()
    return cfg, Vision(cfg), load_groups()


cfg, vision, groups = load()
st.title("Snake Risk Triage (Offline)")
st.caption("Ye sirf madad hai, medical ya expert salah nahi.")
file = st.file_uploader("Saanp ki photo daalo", type=["jpg", "jpeg", "png"])

if file:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(image, width=400)
    result = decide(vision.analyse(image), cfg, groups)
    show = {"HIGH": st.error, "UNKNOWN": st.warning,
            "MODERATE": st.warning, "LOW": st.success}[result.risk]
    show(f"RISK: {result.risk}")
    st.write("**Wajah:**", result.reason)
    if result.species:
        st.write("**Andaaza:**", result.species)
    if result.alert and st.session_state.get("alerted") != file.file_id:
        st.session_state["alerted"] = file.file_id
        subprocess.Popen([sys.executable, str(ROOT / "alert.py")], cwd=str(ROOT))
    st.subheader("Kya karein")
    if result.risk in ("HIGH", "UNKNOWN"):
        st.write("Door raho. Bachchon aur janwaron ko hatao. "
                 "Snake rescuer / forest department / 108 ko call karo.")
    else:
        st.write("Door raho, saanp ko maaro mat. Wo chuhe khaakar fasal ki madad karta hai.")
    st.info("Saanp ne kaata ho to turant 108 / hospital. (Expert review baaki)")
    st.caption(result.disclaimer)
'''

Path("src/api_or_ui/ui.py").write_text(UI, encoding="utf-8")
print("Step 6 ban gaya")