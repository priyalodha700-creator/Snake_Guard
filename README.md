# Snake_Guard

Offline-first multimodal snake triage prototype for **13 Indian snake species** — combining computer vision, acoustic cues, a safety rule engine, and an `UNKNOWN` fallback to avoid false-safe alerts.

> **Safety Disclaimer:** This repository is a research/academic prototype for triage and decision support only. It is **not** a medical or emergency-response substitute. In any snakebite or wildlife emergency, contact local emergency services, hospitals, or forest authorities immediately.

## Architecture & Scope

- **Vision + Acoustic Triage:** Evaluates visual and audio cues offline without requiring cloud APIs.
- **Safety Rule Engine:** Applies conservative risk tiers (`LOW`, `MODERATE`, `HIGH`, `UNKNOWN`) with voice/audio alerts (`voice_*.wav`, `khatra.wav`).
- **Lightweight GitHub Repo:** Source code, configs, tests, and runtime alert audio live here; heavy `.pt` checkpoints and raw datasets are kept on Google Drive.

## Repository Structure

```text
Snake_Guard/
├── assets/
├── config/
├── logs/
├── src/
├── tests/
├── alert.py
├── bench.py
├── khatra.wav
├── pytest.ini
├── requirements.txt
├── voice_HIGH.wav
├── voice_LOW.wav
├── voice_MODERATE.wav
└── voice_UNKNOWN.wav
```

## Setup (Anaconda / Windows)

1. Clone the repository:
   ```bash
   git clone [https://github.com/priyalodha700-creator/Snake_Guard.git](https://github.com/priyalodha700-creator/Snake_Guard.git)
   cd Snake_Guard
   ```
2. Activate your environment (or create `snake314`) and install dependencies:
   ```bash
   conda activate snake314
   pip install -r requirements.txt
   ```
3. Download the external model weights and datasets from Google Drive (links below) and place the `.pt` files in the path expected by `config/`.

## External Assets (Google Drive)

- **Model Weights (`.pt`):** `https://drive.google.com/file/d/1FQTddbSdBinMO_b2W59x_jvVe1t3XQun/view?usp=sharing`
- **Datasets / Samples:** `https://drive.google.com/file/d/1TosKYmh9Bk9hIUp_inDJ4w2Pu1CMhzvM/view?usp=sharing`

## Running & Testing

- **Tests:**
  ```bash
  pytest
  ```
- **Benchmark:**
  ```bash
  python bench.py
  ```
- **Alert Module:**
  ```bash
  python alert.py
  ```

## Author

- **Priya Lodha** (`priyalodha700-creator`) — B.Tech Data Science student, Rabindranath Tagore University, Bhopal
