"""SnakeGuard dashboard.  Run: streamlit run src/api_or_ui/ui.py"""
import base64
import csv
import hashlib
import io
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.common.config import load_config
from src.fusion.triage import Triage, decide, load_groups
from src.vision.classifier import Vision

END = "</" + "div>"
SEVERITY = {"LOW": 0, "MODERATE": 1, "UNKNOWN": 2, "HIGH": 3}
HISTORY = ROOT / "data" / "history.csv"
DISCLAIMER_EN = ("Decision-support prototype only. Not medical or expert advice. "
                 "Keep a safe distance from any snake.")
PAGES = [("Home", "🏠"), ("Camera", "📷"), ("Video", "🎞️"), ("History", "🕘"),
         ("Settings", "⚙️")]

st.set_page_config(page_title="SnakeGuard", page_icon="🐍", layout="wide",
                   initial_sidebar_state="expanded")

if "page" not in st.session_state:
    st.session_state["page"] = "Home"


def hero_css() -> str:
    layers = ["linear-gradient(90deg, #06140f 0%, #06140f 36%, rgba(6,20,15,0) 70%)"]
    photo = ROOT / "assets" / "hero.jpg"
    if photo.exists():
        data = base64.b64encode(photo.read_bytes()).decode()
        layers.append("url(data:image/jpeg;base64," + data
                      + ") right center / auto 100% no-repeat")
    layers.append("linear-gradient(135deg, #0b3a2a, #06140f)")
    return ".stApp .hero {background: " + ", ".join(layers) + ";}"


CSS = """
header[data-testid="stHeader"] {background: transparent;}
.stApp {background: radial-gradient(1100px 650px at 85% -8%, #0f4030 0%, #06140f 58%) fixed;}
.block-container {padding-top: 1rem; max-width: 1320px;}
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp span,
.stApp small {color: #e3f2ea;}
section[data-testid="stSidebar"] {background: #050f0b; border-right: 1px solid rgba(62,207,142,0.18);}
section[data-testid="stSidebar"] button {width: 100%; justify-content: flex-start; text-align: left;
    background: transparent; border: 1px solid transparent; color: #d5e8de;
    padding: 0.55rem 0.9rem; border-radius: 12px;}
section[data-testid="stSidebar"] button:hover {border: 1px solid rgba(62,207,142,0.4);}
section[data-testid="stSidebar"] button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, rgba(62,207,142,0.30), rgba(62,207,142,0.08));
    border: 1px solid rgba(62,207,142,0.6); color: #ffffff;}
.stButton button {border-radius: 12px; border: 1px solid rgba(62,207,142,0.5);
    background: rgba(62,207,142,0.12); color: #e3f2ea;}
[data-testid="stFileUploaderDropzone"] {background: rgba(7,24,18,0.8);
    border: 1px dashed rgba(62,207,142,0.5);}
.stApp .brand {display: flex; align-items: center; gap: 10px; padding: 6px 4px 16px 4px;}
.stApp .brand .logo {font-size: 2.1rem;}
.stApp .brand b {font-size: 1.45rem; color: #5eeaa7;}
.stApp .brand small {display: block; opacity: 0.7;}
.stApp .ready {background: rgba(7,24,18,0.9); border: 1px solid rgba(62,207,142,0.3);
    border-radius: 14px; padding: 12px 14px; margin-top: 30px; font-size: 0.85rem;}
.stApp .ready small {display: block; opacity: 0.65; margin-top: 4px;}
.stApp .hero {border: 1px solid rgba(62,207,142,0.28); border-radius: 18px;
    padding: 30px 34px; min-height: 230px;}
.stApp .hero .hello {opacity: 0.85; font-size: 1.05rem;}
.stApp .hero h1 {margin: 6px 0 10px 0; font-size: 2.5rem; font-weight: 800;}
.stApp .hero p {opacity: 0.92; font-size: 1.05rem; line-height: 1.5; max-width: 520px;}
.stApp .strip {display: flex; align-items: center; gap: 12px; background: rgba(7,24,18,0.86);
    border: 1px solid rgba(62,207,142,0.28); border-radius: 16px; padding: 16px 22px;
    margin: 14px 0 18px 0;}
.stApp .strip .item {flex: 1; display: flex; align-items: center; gap: 12px;
    border-right: 1px solid rgba(255,255,255,0.10);}
.stApp .strip .item:last-child {border-right: none; justify-content: center;}
.stApp .strip .ic {width: 46px; height: 46px; border-radius: 50%; display: flex;
    align-items: center; justify-content: center; font-size: 1.3rem;
    background: rgba(62,207,142,0.12); border: 1px solid rgba(62,207,142,0.45);}
.stApp .strip b {display: block;}
.stApp .strip small {opacity: 0.7;}
.stApp .strip .tl {letter-spacing: 3px; font-size: 0.72rem; opacity: 0.7;}
.stApp .card {background: rgba(7,24,18,0.86); border: 1px solid rgba(62,207,142,0.30);
    border-radius: 16px; padding: 18px 20px; margin-bottom: 14px;}
.stApp .card h3 {margin: 0 0 8px 0; font-size: 1.15rem;}
.stApp .row {display: flex; justify-content: space-between; align-items: center; gap: 12px;}
.stApp .pill {display: inline-block; padding: 4px 14px; border-radius: 20px;
    font-size: 0.78rem; font-weight: 700; letter-spacing: 1px;}
.stApp .name {font-size: 1.55rem; font-weight: 700; margin-top: 10px;}
.stApp .sci {opacity: 0.75; font-style: italic;}
.stApp .tag {display: inline-block; border: 1px solid rgba(255,255,255,0.28);
    border-radius: 12px; padding: 1px 10px; font-size: 0.78rem; margin-top: 6px;}
.stApp .why {opacity: 0.8; font-size: 0.88rem; margin-top: 8px;}
.stApp .ring {width: 82px; height: 82px; border-radius: 50%; display: flex;
    align-items: center; justify-content: center;}
.stApp .ringin {width: 64px; height: 64px; border-radius: 50%; background: #071a13;
    display: flex; flex-direction: column; align-items: center; justify-content: center;}
.stApp .ringin b {font-size: 1.05rem; line-height: 1.1;}
.stApp .ringin small {font-size: 0.6rem; opacity: 0.7;}
.stApp .two {display: flex; gap: 24px; border-top: 1px solid rgba(255,255,255,0.10);
    margin-top: 14px; padding-top: 14px;}
.stApp .two > div {flex: 1;}
.stApp .lab {opacity: 0.7; font-size: 0.82rem; margin-bottom: 4px;}
.stApp .note {margin-top: 14px; background: rgba(62,207,142,0.10);
    border: 1px solid rgba(62,207,142,0.40); border-radius: 12px; padding: 10px 14px;
    font-size: 0.85rem;}
.stApp .dots {margin: 6px 0 0 0; padding-left: 20px;}
.stApp .dots li {margin: 7px 0;}
.stApp .dots li::marker {color: #3ecf8e;}
.stApp .chip {display: inline-block; background: rgba(7,24,18,0.92);
    border: 1px solid rgba(62,207,142,0.35); border-radius: 10px; padding: 6px 12px;
    margin-bottom: 8px; font-size: 0.85rem;}
.stApp .sos {display: flex; align-items: center; gap: 14px; background: rgba(10,58,40,0.78);
    border: 1px solid rgba(62,207,142,0.5); border-radius: 16px; padding: 14px 20px;
    margin: 4px 0 10px 0; font-size: 1.05rem;}
.stApp .sos .phone {width: 44px; height: 44px; border-radius: 50%; background: #1f8f5f;
    display: flex; align-items: center; justify-content: center; font-size: 1.3rem;}
.stApp .sos b {font-size: 1.5rem; color: #5eeaa7;}
.stApp .ph {margin: 4px 0 12px 0; font-weight: 800;}
"""
st.markdown("<style>" + hero_css() + CSS + "</style>", unsafe_allow_html=True)


@st.cache_resource
def load():
    config = load_config()
    return config, Vision(config), load_groups()


cfg, vision, groups = load()

RISK_COLOR = {"HIGH": "#e53935", "UNKNOWN": "#607d8b", "MODERATE": "#f9a825", "LOW": "#2fbf71"}
PILL = {"HIGH": "ALERT", "UNKNOWN": "UNCERTAIN", "MODERATE": "IDENTIFIED", "LOW": "IDENTIFIED"}
SCI = {
    "Spectacled Cobra": "Naja naja",
    "Monocled Cobra": "Naja kaouthia",
    "King Cobra": "Ophiophagus hannah",
    "Common Krait": "Bungarus caeruleus",
    "Russell's Viper": "Daboia russelii",
    "Saw-scaled Viper": "Echis carinatus",
    "Green Tree Vine": "Ahaetulla nasuta",
    "Banded Racer": "Argyrogamma fasciolata",
    "Checkered Keelback": "Fowlea piscator",
    "Common Rat Snake": "Ptyas mucosa",
    "Common Sand Boa": "Eryx conicus",
    "Common Trinket": "Coelognathus helena",
    "Indian Rock Python": "Python molurus",
}
REASON_EN = {
    "Venomous ya anjaan saanp ki sambhavna": "Venomous or unrecognised species likely (top-3 danger rule)",
    "Pehchaan pakki nahi": "Prediction confidence below decision threshold",
    "Non-venomous lag raha hai": "High-confidence non-venomous prediction",
    "Shayad non-venomous": "Probably non-venomous, residual venom probability remains",
    "Photo andheri hai": "Frame rejected by quality gate: low brightness",
    "Photo dhundhli hai": "Frame rejected by quality gate: low sharpness",
    "Saanp nahi dikha": "Gatekeeper: no snake detected",
    "Model file nahi mili": "Model weights unavailable",
}
INFO = {
    "Spectacled Cobra": ("ज़हरीला। नसों पर असर और काटने की जगह पर घाव हो सकता है। तुरंत अस्पताल।",
                         "Venomous. Neurotoxic effects and local tissue damage are possible."),
    "Monocled Cobra": ("ज़हरीला। नसों पर असर और काटने की जगह पर घाव हो सकता है। तुरंत अस्पताल।",
                       "Venomous. Neurotoxic effects and local tissue damage are possible."),
    "King Cobra": ("ज़हरीला और बहुत बड़ा। काटना बहुत खतरनाक है। तुरंत अस्पताल।",
                   "Venomous and very large. A bite is extremely dangerous."),
    "Common Krait": ("ज़हरीला। काटने पर दर्द कम हो सकता है, पर नसों पर असर पड़ता है। तुरंत अस्पताल।",
                     "Venomous. The bite may be nearly painless but is neurotoxic."),
    "Russell's Viper": ("ज़हरीला। खून बहना और किडनी को नुकसान हो सकता है। तुरंत अस्पताल।",
                        "Venomous. Haemotoxic: bleeding disorders and kidney injury are possible."),
    "Saw-scaled Viper": ("ज़हरीला। खून बहना और किडनी को नुकसान हो सकता है। तुरंत अस्पताल।",
                         "Venomous. Haemotoxic: bleeding disorders and kidney injury are possible."),
    "Green Tree Vine": ("हल्का ज़हरीला माना जाता है। सावधान रहें, विशेषज्ञ से जाँच करवाएँ।",
                        "Considered mildly venomous. Treat with caution; expert verification pending."),
    "Indian Rock Python": ("ज़हरीला नहीं, पर बड़ा है और काट सकता है। पास न जाएँ।",
                           "Non-venomous constrictor, but large and able to bite."),
}
DEFAULT_SAFE = ("ज़हरीला नहीं माना जाता, पर छेड़ने पर काट सकता है।",
                "Not considered venomous, but may bite if disturbed.")
DEFAULT_RISKY = ("ज़हरीला माना जाता है। तुरंत अस्पताल।",
                 "Treated as venomous. Seek hospital care if bitten.")
UNKNOWN_INFO = ("पहचान पक्की नहीं है। सावधान रहिए और दूर से साफ फोटो लीजिए।",
                "Species could not be confirmed. Stay cautious and capture a clearer image.")
ACTIONS = {
    "danger": [
        "Move away calmly and keep a safe distance.",
        "Do not try to catch, handle or kill the snake.",
        "Keep children and pets away.",
        "Contact a snake rescuer or the forest department.",
        "If bitten, go to a hospital at once and call 108.",
    ],
    "unsure": [
        "Do not approach. Treat the snake as potentially venomous.",
        "Capture a clearer image from a safe distance.",
        "Keep children and pets away.",
        "Contact a snake rescuer if it is inside a living area.",
    ],
    "calm": [
        "Keep a safe distance and let it move away on its own.",
        "Do not try to catch, handle or kill the snake.",
        "Non-venomous snakes control rodents and protect crops.",
        "Keep children and pets away.",
    ],
}
ACTIONS_HI = {
    "danger": "सांप से दूर रहिए। बच्चों और पशुओं को हटाइए। "
              "स्नेक रेस्क्यूअर / वन विभाग / 108 को कॉल करें।",
    "unsure": "दूर से साफ फोटो लीजिए। अगर सच में सांप है तो दूर रहिए "
              "और रेस्क्यूअर को बुलाइए।",
    "calm": "दूरी बनाए रखिए और सांप को मारिए मत। "
            "हानिरहित सांप चूहे खाकर फसल की मदद करते हैं।",
}
FIRST_AID = [
    "Keep the person calm and still. Limit movement of the bitten limb.",
    "Remove rings, watches and tight clothing near the bite before swelling starts.",
    "Do NOT cut the wound, suck out venom, apply ice or tie a tight tourniquet.",
    "Do not give alcohol or self-medicate.",
    "Reach a hospital with antivenom facilities immediately. Note the time of the bite.",
]


def en_reason(text: str) -> str:
    for key, value in REASON_EN.items():
        text = text.replace(key, value)
    return text


def wide_button(label: str, **kwargs) -> bool:
    try:
        return st.button(label, width="stretch", **kwargs)
    except TypeError:
        return st.button(label, use_container_width=True, **kwargs)


def show_image(img) -> None:
    try:
        st.image(img, width="stretch")
    except Exception:
        st.image(img, use_container_width=True)


def play_alert(level: str, uid: str) -> None:
    if not st.session_state.get("sound_on", True):
        return
    if st.session_state.get("alerted") == uid:
        return
    st.session_state["alerted"] = uid
    log = open(ROOT / "logs" / "alert_error.log", "w")
    subprocess.Popen([sys.executable, str(ROOT / "alert.py"), level],
                     cwd=str(ROOT), stderr=log)
    st.toast("🔊 " + level + " alert")


def log_history(source: str, result, conf, uid: str) -> None:
    if "logged" not in st.session_state:
        st.session_state["logged"] = set()
    if uid in st.session_state["logged"]:
        return
    st.session_state["logged"].add(uid)
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    fresh = not HISTORY.exists()
    with open(HISTORY, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if fresh:
            writer.writerow(["time", "source", "risk", "species", "confidence"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), source, result.risk,
                         result.species or "", "" if conf is None else round(conf, 3)])


def prob_chart(probs: dict) -> None:
    top = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:5]
    frame = pd.DataFrame({"Confidence (%)": [p * 100 for _, p in top]},
                         index=[n for n, _ in top])
    st.caption("Calibrated class probabilities (top 5)")
    try:
        st.bar_chart(frame, horizontal=True)
    except TypeError:
        st.bar_chart(frame)


def ring(conf) -> str:
    if conf is None:
        deg, text = 0, "-"
    else:
        deg, text = int(conf * 360), format(conf, ".0%")
    back = ("conic-gradient(#3ecf8e 0deg " + str(deg) + "deg, rgba(255,255,255,0.14) "
            + str(deg) + "deg 360deg)")
    return ('<div class="ring" style="background:' + back + '"><div class="ringin"><b>'
            + text + "</b><small>Confidence</small>" + END + END)


def identified_card(result, conf) -> str:
    color = RISK_COLOR[result.risk]
    name = result.species or "Species not identified"
    sci = SCI.get(result.species, "")
    group = groups.get(result.species, "D") if result.species else "D"
    if result.risk == "UNKNOWN" or not result.species:
        venom, venom_sub, venom_color = "Undetermined", "Treat as potentially venomous", "#b0bec5"
        tag = "Unverified"
    elif group == "C":
        venom, venom_sub, venom_color = "Non-venomous", "(Generally considered)", "#3ecf8e"
        tag = "Non-venomous"
    else:
        venom, venom_sub, venom_color = "Venomous", "(Generally considered)", "#ff7b72"
        tag = "Venomous"
    parts = [
        '<div class="card"><div class="row"><div>',
        '<span class="pill" style="background:' + color + '33;color:' + color
        + ';border:1px solid ' + color + '">● ' + PILL[result.risk] + "</span>",
        '<div class="name">' + name + "</div>",
        ('<div class="sci">(' + sci + ")</div>") if sci else "",
        '<span class="tag">' + tag + "</span>",
        "</div>" + ring(conf) + END,
        '<div class="why">Reason: ' + en_reason(result.reason) + END,
        '<div class="two"><div><div class="lab">Risk Level</div>',
        '<span class="pill" style="background:' + color + '33;color:' + color
        + ';border:1px solid ' + color + '">' + result.risk + "</span>" + END,
        '<div><div class="lab">Venom Status</div><b style="color:' + venom_color + '">'
        + venom + "</b><br><small>" + venom_sub + "</small>" + END + END,
        '<div class="note">ℹ️ Note: AI prediction is based on visual analysis and cannot '
        "confirm venom status with 100% accuracy. Always exercise caution." + END,
        END,
    ]
    return "".join(parts)


def bullets(items) -> str:
    return '<ul class="dots">' + "".join("<li>" + i + "</li>" for i in items) + "</ul>"


def render(seen, result, image, source: str, size_label: str = "") -> None:
    conf = None
    if seen is not None and seen.probs:
        conf = max(seen.probs.values())
    if result.species:
        default = DEFAULT_RISKY if result.risk == "HIGH" else DEFAULT_SAFE
        can_hi, can_en = INFO.get(result.species, default)
    else:
        can_hi, can_en = UNKNOWN_INFO
    key = {"HIGH": "danger", "UNKNOWN": "unsure"}.get(result.risk, "calm")

    left, right = st.columns(2, gap="large")
    with left:
        label = "🖼️ " + source + ((" · " + size_label) if size_label else "")
        st.markdown('<div class="chip">' + label + END, unsafe_allow_html=True)
        show_image(image)
        if seen is not None and seen.probs:
            prob_chart(seen.probs)
        elif seen is not None:
            st.caption("Quality / gatekeeper status: " + seen.status)
    with right:
        st.markdown(identified_card(result, conf), unsafe_allow_html=True)

    clinical = [can_en,
                "Do not approach, even if it appears calm." if key != "calm"
                else "May bite if disturbed or cornered.",
                "Species notes are pending expert review."]
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown('<div class="card"><h3>➕ Clinical / Safety Note</h3>'
                    + bullets(clinical) + END, unsafe_allow_html=True)
    with col_b:
        st.markdown('<div class="card"><h3>✅ Recommended Actions</h3>'
                    + bullets(ACTIONS[key]) + END, unsafe_allow_html=True)

    st.markdown('<div class="sos"><div class="phone">📞' + END
                + "<div>If bitten, call <b>108</b> or seek emergency medical care "
                "immediately." + END + END, unsafe_allow_html=True)
    with st.expander("Emergency guide"):
        for step in FIRST_AID:
            st.write("• " + step)
        st.caption("Pending expert review. Follow local medical advice.")
    if st.session_state.get("show_hindi", True):
        with st.expander("हिंदी में देखें / View in Hindi"):
            st.write(can_hi)
            st.write(ACTIONS_HI[key])
    st.caption(DISCLAIMER_EN)


def handle_image(data: bytes, source: str) -> None:
    uid = hashlib.md5(data).hexdigest()
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    seen = vision.analyse(image)
    result = decide(seen, cfg, groups)
    size = format(len(data) / 1_000_000, ".1f") + " MB"
    render(seen, result, image, source, size)
    conf = max(seen.probs.values()) if seen.probs else None
    log_history(source, result, conf, uid)
    play_alert(result.risk, uid)


def analyse_video(path: str, step_s: float = 0.5, max_frames: int = 60):
    """Har step_s second ka frame check karo. Koi bhi HIGH frame ho to video HIGH."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, int(fps * step_s))
    rows, best, i = [], {}, 0
    bar = st.progress(0.0)
    while len(rows) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            seen = vision.analyse(img)
            res = decide(seen, cfg, groups)
            venom = float("nan")
            conf = 0.0
            if seen.probs:
                venom = sum(p for n, p in seen.probs.items()
                            if groups.get(n, "D") != "C") * 100
                conf = max(seen.probs.values())
            rows.append({"time_s": round(i / fps, 1), "risk": res.risk,
                         "species": res.species, "venom_score": venom})
            if res.risk not in best or conf > best[res.risk][0]:
                best[res.risk] = (conf, img, seen)
            bar.progress(min(i / total, 1.0))
        i += 1
    cap.release()
    bar.empty()
    if not rows:
        return [], None, None, None
    counts = Counter(r["risk"] for r in rows)
    if counts["HIGH"] >= 1:
        final = "HIGH"
    else:
        final = max(counts, key=lambda k: (counts[k], SEVERITY[k]))
    names = Counter(r["species"] for r in rows if r["risk"] == final and r["species"])
    species = names.most_common(1)[0][0] if names else None
    reason = str(counts[final]) + " of " + str(len(rows)) + " sampled frames classified " + final
    return rows, best[final][1], best[final][2], Triage(final, reason, species)


def page_title(text: str) -> None:
    st.markdown('<h2 class="ph">' + text + "</h2>", unsafe_allow_html=True)


# ---- sidebar ----
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">🐍' + END
                + "<div><b>SnakeGuard</b><small>AI-Powered Snake Safety</small>" + END + END,
                unsafe_allow_html=True)
    for page_name, page_icon in PAGES:
        active = st.session_state["page"] == page_name
        if wide_button(page_icon + "   " + page_name, key="nav_" + page_name,
                       type="primary" if active else "secondary"):
            st.session_state["page"] = page_name
            st.rerun()
    ok_species = vision.species is not None
    ok_gate = vision.gate is not None
    dot = "#3ecf8e" if ok_species else "#e53935"
    title = "System Ready" if ok_species else "Model missing"
    detail = ("Species model: " + ("OK" if ok_species else "missing")
              + " · Gatekeeper: " + ("OK" if ok_gate else "off"))
    st.markdown('<div class="ready"><span style="color:' + dot + '">●</span> <b>' + title
                + "</b><small>" + detail + "</small>" + END, unsafe_allow_html=True)

# ---- pages ----
page = st.session_state["page"]

if page == "Home":
    hero = "".join([
        '<div class="hero"><div class="hello">Welcome back,</div>',
        "<h1>Stay Alert. Stay Safe.</h1>",
        "<p>AI-powered snake detection and risk assessment for a safer tomorrow.</p>",
        END,
    ])
    strip = "".join([
        '<div class="strip">',
        '<div class="item"><div class="ic">📷' + END + "<div><b>Detect</b><small>"
        "Identify snakes from photo or video</small>" + END + END,
        '<div class="item"><div class="ic">🛡️' + END + "<div><b>Assess</b><small>"
        "Check venom and risk level</small>" + END + END,
        '<div class="item"><div class="ic">⚡' + END + "<div><b>Get Notified</b><small>"
        "Take action, stay safe</small>" + END + END,
        '<div class="item"><div class="tl">TECHNOLOGY<br>MEETS NATURE' + END + END,
        END,
    ])
    st.markdown(hero + strip, unsafe_allow_html=True)
    upload = st.file_uploader("Upload a snake photo", type=["jpg", "jpeg", "png"],
                              key="home_upload")
    if upload:
        handle_image(upload.getvalue(), "Uploaded image")
    else:
        st.info("Upload a photo to run the analysis. Use the Camera page to capture one, "
                "or the Video page for video files.")

elif page == "Camera":
    page_title("Camera")
    shot = st.camera_input("Capture a photo")
    if shot:
        handle_image(shot.getvalue(), "Camera capture")
    st.markdown('<div class="card"><h3>📡 Live monitor and recording</h3>'
                "Opens a separate window that watches the webcam continuously. "
                "Keys: <b>q</b> quit, <b>r</b> start/stop recording. Recordings are saved in "
                "<code>data\\recordings</code> and can be analysed on the Video page." + END,
                unsafe_allow_html=True)
    if st.button("▶ Start live monitor"):
        subprocess.Popen([sys.executable, "-m", "src.api_or_ui.live"], cwd=str(ROOT))
        st.success("Live monitor window is opening (a few seconds).")

elif page == "Video":
    page_title("Video analysis")
    clip = st.file_uploader("Upload a video (a frame is sampled every 0.5 s, max 60 frames)",
                            type=["mp4", "mov", "avi", "mkv"], key="video_file")
    if clip:
        data = clip.getvalue()
        uid = hashlib.md5(data).hexdigest()
        key = "video_" + uid
        if key not in st.session_state:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(clip.name).suffix)
            tmp.write(data)
            tmp.close()
            with st.spinner("Analysing frames..."):
                st.session_state[key] = analyse_video(tmp.name)
        rows, frame_img, frame_seen, verdict = st.session_state[key]
        if not rows:
            st.error("Could not read this video. Try another file.")
        else:
            counts = Counter(r["risk"] for r in rows)
            for col, level in zip(st.columns(4), ("HIGH", "UNKNOWN", "MODERATE", "LOW")):
                col.metric(level + " frames", counts[level])
            timeline = pd.DataFrame(rows).set_index("time_s")[["venom_score"]]
            timeline.columns = ["Venom-risk score (%)"]
            st.caption("Venom-risk score per analysed frame")
            st.line_chart(timeline)
            render(frame_seen, verdict, frame_img, "Video · representative frame")
            vconf = max(frame_seen.probs.values()) if frame_seen.probs else None
            log_history("Video", verdict, vconf, uid)
            play_alert(verdict.risk, uid)

elif page == "History":
    page_title("History")
    if not HISTORY.exists():
        st.info("No analyses yet. Results will appear here after you analyse a photo or video.")
    else:
        frame = pd.read_csv(HISTORY)
        total = len(frame)
        high = int((frame["risk"] == "HIGH").sum())
        col1, col2, col3 = st.columns(3)
        col1.metric("Analyses", total)
        col2.metric("High-risk alerts", high)
        col3.metric("Unknown / uncertain", int((frame["risk"] == "UNKNOWN").sum()))
        order = ["LOW", "MODERATE", "UNKNOWN", "HIGH"]
        counts = frame["risk"].value_counts().reindex(order).fillna(0)
        st.caption("Analyses by risk level")
        st.bar_chart(counts)
        st.dataframe(frame.iloc[::-1].head(200))

else:
    page_title("Settings")
    st.session_state["sound_on"] = st.toggle(
        "Voice and siren alerts", value=st.session_state.get("sound_on", True))
    st.session_state["show_hindi"] = st.toggle(
        "Show Hindi translations (हिंदी)", value=st.session_state.get("show_hindi", True))
    st.markdown('<div class="card"><h3>Decision thresholds</h3>'
                "Read from <code>config/config.yaml</code>. Edit that file to change them."
                + END, unsafe_allow_html=True)
    rows = [(k, str(v)) for k, v in cfg["thresholds"].items()]
    rows.append(("device", str(cfg["device"])))
    st.table(pd.DataFrame(rows, columns=["Parameter", "Value"]))
    st.caption(DISCLAIMER_EN)
