# Real-Time Audio Intelligence System for Industrial Machine Fault Detection

A local, Streamlit-based predictive-maintenance system that listens to industrial
machine sound (uploaded WAV or live microphone) and runs **two independent
approaches**:

1. **Machine-condition classification** — Random Forest, XGBoost, CNN
2. **Anomaly detection** — Autoencoder, Isolation Forest, One-Class SVM

Both run locally (no paid APIs). They are trained, evaluated and reported
**separately**, and merged only at interpretation time.

---

## Architecture

```mermaid
flowchart LR
    IN["WAV upload<br/>/ live mic"] --> PRE["Preprocess<br/>resample · mono<br/>normalize · segment"]
    PRE --> FEAT["Feature extraction<br/>MFCC · mel-spectrogram<br/>spectral stats"]

    FEAT --> CLF["Approach 1 — Classification<br/>Random Forest · XGBoost · CNN"]
    FEAT --> ANO["Approach 2 — Anomaly detection<br/>Autoencoder · IsolationForest · One-Class SVM"]

    CLF --> ENG["Prediction engine<br/>combine + interpretation rules"]
    ANO --> ENG
    ENG --> UI["Streamlit dashboard<br/>7 pages · alerts · history"]

    CFG["config.py<br/>single source of truth"] -.-> PRE
    CFG -.-> FEAT
    CFG -.-> CLF
    CFG -.-> ANO

    DATA["Data<br/>synthetic demo · MIMII/DCASE"] --> META["Metadata + leakage-safe split<br/>grouped by machine identity"]
    META --> FEAT
```

The two approaches never share a metric: classification is scored with
accuracy / F1 / confusion matrix, anomaly detection with ROC-AUC / PR-AUC / FPR.
`config.py` feeds identical preprocessing and feature parameters to both training
and inference, so they cannot drift.

---

## Quick start (runs out of the box, no downloads)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# For a smaller CPU-only PyTorch wheel:
# pip install torch --index-url https://download.pytorch.org/whl/cpu

python run_pipeline.py        # generates synthetic demo data + trains everything (~15s)
streamlit run app.py          # open the dashboard
```

You can also click **Run demo pipeline** on the Home page instead of running
`run_pipeline.py` manually.

Run the smoke test any time:

```bash
python tests/test_smoke.py        # or: python -m pytest tests/ -q
```

---

## ⚠️ Dataset reality — please read

The target taxonomy is five classes: *Normal Machine, Bearing Fault, Motor Fault,
Gear Fault, Background Factory Noise*. **These labels do not exist in MIMII or
DCASE Task 2.** Those datasets are built for **unsupervised, normal-vs-anomalous**
detection:

- Per-clip labels are only `normal` / `anomalous`, per machine *type*
  (fan, pump, valve, slider; MIMII DG/DUE add gearbox and bearing).
- There is **no** `Motor Fault` class anywhere.
- `Bearing` / `Gearbox` are machine *types*, not supervised fault labels.
- Factory noise is mixed **into** every recording — it is not a separate class.

So the system uses a `LABEL_SCHEME` setting with three honest options:

| scheme | what it predicts | backed by MIMII/DCASE? |
|---|---|---|
| `fault_type_5class` | the 5 target classes | **No** — only in demo mode or with your own fault-typed audio |
| `normal_vs_anomalous` | Normal vs Anomalous | **Yes** |
| `machine_type` | fan / pump / valve / … | **Yes** |

The Classification page badges every class as *data-backed* or *no data*, and an
anomaly with no confident, data-backed fault class is reported as an
**unexplained anomaly** — never an invented fault type.

```bash
# Example: train honestly on real MIMII/DCASE
IAIS_DATA_MODE=real IAIS_LABEL_SCHEME=normal_vs_anomalous python run_pipeline.py
```

---

## Using real MIMII / DCASE data

1. Download MIMII (Zenodo) and/or DCASE Task 2 development data.
2. Place the WAVs under `data/real/`, keeping the standard layout, e.g.:
   ```
   data/real/fan/train/normal_id_00_00000000.wav
   data/real/fan/test/anomaly_id_00_00000012.wav
   ```
   The scanner reads `<machine_type>/<split>/<normal|anomaly>_id_XX_*.wav`.
3. Run with `IAIS_DATA_MODE=real` (or `mixed`) and a supported `LABEL_SCHEME`.

The data mode is bannered everywhere, so demo and real results are never confused.

---

## Configuration

Everything lives in **`config.py`** — the single source of truth imported by both
training and inference, so preprocessing can never drift between the two. Common
overrides via environment variables:

| env var | default | meaning |
|---|---|---|
| `IAIS_DATA_MODE` | `demo` | `demo` / `real` / `mixed` |
| `IAIS_LABEL_SCHEME` | `fault_type_5class` | active label scheme |
| `IAIS_CNN_EPOCHS` | `15` | CNN training epochs |
| `IAIS_AE_EPOCHS` | `40` | autoencoder epochs |

---

## How it stays honest (data integrity)

- **No leakage**: recordings are split into train/val/test **by machine identity**
  *before* segmentation, so segments from one machine never cross splits.
- **No fabricated results**: every metric comes from models actually trained on the
  loaded audio and evaluated on a held-out test set. Demo data is synthetic but the
  training and metrics are real, and it is clearly labelled synthetic everywhere.
- **Best model is chosen from results**, not assumed (classifier by test accuracy,
  detector by ROC-AUC).
- **Tasks kept separate**: classification uses accuracy/F1/confusion matrix; anomaly
  detection uses ROC-AUC/PR-AUC/FPR. They are never compared as one task.

---

## Project structure

```
industrial_audio_intelligence/
├── app.py                 # Streamlit entry (Home + pipeline controls)
├── config.py              # single source of truth
├── run_pipeline.py        # end-to-end: data → features → train → reports
├── audio/                 # loader, preprocessing, feature_extraction, live_audio
├── datasets/              # synthetic_demo, dataset_loader, metadata_mapper, validation
├── models/                # random_forest, xgboost, cnn, autoencoder, isolation_forest, one_class_svm
├── training/              # feature_builder, train_classifier, train_anomaly, evaluate_models
├── inference/             # classifier_inference, anomaly_inference, prediction_engine
├── utils/                 # config helpers, theme, plots, app_state, logging
├── pages/                 # 1_Dashboard … 7_Alerts_History
├── saved_models/          # trained models (created by the pipeline)
├── reports/               # metrics JSON (created by the pipeline)
└── tests/test_smoke.py
```

---

## Real-time microphone notes

Streamlit does **not** support continuous microphone streaming natively, so:

- **Browser microphone** (`streamlit-webrtc`) — captures from the user's browser;
  works when the app is deployed. Recommended.
- **Local server microphone** (`sounddevice`) — captures from the machine *running*
  Streamlit; only meaningful for a local run, and bannered as such.

Both feed a thread-safe queue, so capture never blocks the UI. **File upload always
works** regardless of microphone availability.

---

## Troubleshooting

- *No module named `torch`* → install CPU wheel: `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- *`sounddevice` errors on a server* → expected; use the browser microphone or file upload.
- *Classification page shows "no data" classes* → you are on a scheme/real dataset
  that does not contain those labels. This is intended — see *Dataset reality*.
