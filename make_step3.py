from pathlib import Path

SPECIES = """# EXPERT REVIEW BAAKI. A = Big Four, B = baaki venomous, C = non-venomous
"Spectacled Cobra": A
"Common Krait": A
"Russell's Viper": A
"Saw-scaled Viper": A
"King Cobra": B
"Monocled Cobra": B
"Green Tree Vine": B
"Banded Racer": C
"Checkered Keelback": C
"Common Rat Snake": C
"Common Sand Boa": C
"Common Trinket": C
"Indian Rock Python": C
"""

TRIAGE = '''"""Vision aur audio ko jodkar risk ka faisla."""
from dataclasses import dataclass

import yaml

from src.common.config import ROOT, load_config
from src.vision.classifier import VisionResult

DISCLAIMER = "Ye sirf madad hai, medical ya expert salah nahi. Saanp se door rahein."
REASONS = {"dark": "Photo andheri hai", "blurry": "Photo dhundhli hai",
           "no_snake": "Saanp nahi dikha", "model_missing": "Model file nahi mili"}


@dataclass
class Triage:
    risk: str            # LOW, MODERATE, HIGH, UNKNOWN
    reason: str
    species: str | None = None
    disclaimer: str = DISCLAIMER

    @property
    def alert(self) -> bool:
        return self.risk == "HIGH" and self.species is not None


def load_groups() -> dict[str, str]:
    path = ROOT / "config" / "species.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def decide(vision: VisionResult, cfg: dict, groups: dict[str, str],
           audio_suspicious: bool | None = None) -> Triage:
    t = cfg["thresholds"]
    result = _from_vision(vision, t, groups)
    if audio_suspicious and result.risk in ("LOW", "MODERATE"):
        return Triage("HIGH", result.reason + "; shak wali awaaz bhi", result.species)
    return result


def _from_vision(vision: VisionResult, t: dict, groups: dict[str, str]) -> Triage:
    if vision.status != "ok" or not vision.probs:
        return Triage("UNKNOWN", REASONS.get(vision.status, "Result nahi mila"))
    top = sorted(vision.probs.items(), key=lambda x: x[1], reverse=True)[:3]
    name, conf = top[0]
    if conf < t["min_confidence"]:
        return Triage("UNKNOWN", "Pehchaan pakki nahi")
    danger = [(groups.get(n, "D"), -p, n) for n, p in top if p >= t["top3_danger"]]
    group, _, worst = min(danger)
    if group != "C":
        return Triage("HIGH", "Venomous ya anjaan saanp ki sambhavna", worst)
    venom = sum(p for n, p in vision.probs.items() if groups.get(n, "D") != "C")
    if conf >= t["low_confidence"] and venom < t["low_max_venom"]:
        return Triage("LOW", "Non-venomous lag raha hai", name)
    return Triage("MODERATE", "Shayad non-venomous", name)


if __name__ == "__main__":
    cfg, groups = load_config(), load_groups()
    cases = {
        "cobra": VisionResult("ok", {"Spectacled Cobra": .92, "Monocled Cobra": .07}),
        "rat snake": VisionResult("ok", {"Common Rat Snake": .95, "Common Trinket": .04}),
        "mix": VisionResult("ok", {"Common Rat Snake": .70, "Common Krait": .20}),
        "rassi": VisionResult("ok", {"Russell's Viper": .23, "Saw-scaled Viper": .19}),
        "dhundhli": VisionResult("blurry"),
    }
    for label, case in cases.items():
        out = decide(case, cfg, groups)
        print(f"{label:10} {out.risk:8} siren={out.alert}")
'''

Path("config/species.yaml").write_text(SPECIES, encoding="utf-8")
Path("src/fusion/triage.py").write_text(TRIAGE, encoding="utf-8")
print("Step 3 ban gaya")