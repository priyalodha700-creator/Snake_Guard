from pathlib import Path

TESTS = '''import pytest

from src.common.config import load_config
from src.fusion.triage import decide, load_groups
from src.vision.classifier import VisionResult

CFG, GROUPS = load_config(), load_groups()


def run(status="ok", probs=None, audio=None):
    return decide(VisionResult(status, probs or {}), CFG, GROUPS, audio)


def test_cobra_is_high_with_alert():
    out = run(probs={"Spectacled Cobra": .92, "Monocled Cobra": .07})
    assert out.risk == "HIGH" and out.alert


def test_clear_harmless_is_low():
    assert run(probs={"Common Rat Snake": .95, "Common Trinket": .04}).risk == "LOW"


def test_venomous_in_top3_forces_high():
    assert run(probs={"Common Rat Snake": .70, "Common Krait": .20}).risk == "HIGH"


def test_low_confidence_is_unknown():
    out = run(probs={"Russell's Viper": .23, "Saw-scaled Viper": .19})
    assert out.risk == "UNKNOWN" and not out.alert


@pytest.mark.parametrize("status", ["blurry", "dark", "no_snake", "model_missing"])
def test_bad_input_is_unknown(status):
    assert run(status).risk == "UNKNOWN"


def test_audio_can_raise_but_never_lower():
    harmless = {"Common Rat Snake": .95, "Common Trinket": .04}
    assert run(probs=harmless, audio=True).risk == "HIGH"
    cobra = {"Spectacled Cobra": .92}
    assert run(probs=cobra, audio=False).risk == "HIGH"


def test_missing_audio_is_ignored():
    assert run(probs={"Common Rat Snake": .95, "Common Trinket": .04}, audio=None).risk == "LOW"


def test_every_species_has_a_group():
    assert set(GROUPS.values()) <= {"A", "B", "C"}
'''

Path("tests/test_triage.py").write_text(TESTS, encoding="utf-8")
Path("pytest.ini").write_text("[pytest]\\npythonpath = .\\n", encoding="utf-8")
print("Step 7 ban gaya")