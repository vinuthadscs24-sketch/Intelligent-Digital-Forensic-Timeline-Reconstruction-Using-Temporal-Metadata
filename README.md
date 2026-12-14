# Digital Forensic Timeline Analysis — Prototype

## What it demonstrates
- Upload-first Streamlit dashboard with **auto-schema ingestion** (Standard CSV, Plaso `psort`/`l2tcsv`, Windows Event Viewer CSV), optional **two-file merge & cross-compare**, built-in demo dataset picker, and SHA-256 input file hashing for evidence traceability.
- **Advanced forensics (`advanced_forensics.py`):** Subsecond zero-truncation detection, Laplace-smoothed hourly behavioral surprisal (`-log2 P(h)`), and **MITRE ATT&CK®** technique mapping (`T1070.006`, `T1070.001`, `T1078`, `T1059`).
- Vectorized timestamp parsing and UTC conversion while preserving `timestamp_original` and `timestamp_local`.
- Flags missing timestamps, invalid timestamps, epoch-zero/future anomalies, unknown timezones (never silently guessed), and embedded timezone mismatches.
- Rule-based temporal anomaly detection with confidence levels and rule IDs:
  - **Timestamp manipulation indicators:** Logged creation-time changes (e.g., Sysmon Event ID 2) and NTFS `$STANDARD_INFORMATION` vs. `$FILE_NAME` creation mismatches.
  - **Clock-change anchors:** Logged system clock changes (e.g., Windows Event ID 4616).
  - **Ordering conflicts:** Access or modification events preceding earliest recorded creation for the same `entity_key`, plus related creation events.
  - **Cross-source mismatches:** Separates constant pairwise median clock drift across $\ge 3$ shared entities from isolated per-file anomalies.
  - **Duplicate & near-duplicate candidates:** Exact matches and configurable time-window near-duplicates without deleting records.
- Interactive search/filtering, UTC and unverified local-time Plotly timelines, **Before vs. After Validation Order** comparison, **Event Details Inspector**, dedicated review queue (sorted by confidence), live demo-dataset accuracy view, and **CSV / Markdown / PDF** exports.
- **Sessions, Risk Scoring & Provenance (`session_analysis.py`, `visualizations.py`):** 1D time-gap session clustering and burst detection, adaptive **MAD Modified Z-score** cross-source outlier scoring, 0–100 composite entity/event risk scores, interactive **Entity–Source–Anomaly Provenance Graph**, and post-clock-change multi-step sequence correlation.
- **Constrained & verifiable LLM investigator brief** (`llm_summary.py`): summarizes *only* deterministic rule outputs (via Google Gemini API, OpenAI/local Ollama, or an offline deterministic template fallback) and automatically verifies every cited `event_id` and checks against overconfident tampering claims.
- **FastAPI REST backend** (`api.py`): exposes `/health`, `/analyze`, and `/brief` endpoints independently of Streamlit.
- Offline ground-truth evaluation (`evaluate.py`) and log converters (`tools/evtx_to_csv.py`, `tools/plaso_to_csv.py`).

## Run on Windows
1. Install Python 3.10+ if it is not already installed.
2. Open a terminal in the project folder and run:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Open the local URL shown in the terminal (usually `http://localhost:8501`) and upload a CSV or select one of the built-in demo datasets.
4. To run the FastAPI backend:
   ```bash
   uvicorn api:app --reload
   ```

## Run Tests and Evaluation
```bash
python -m pytest -q
python evaluate.py
python evaluate.py --events data/evtx_timestomp.csv --truth data/evtx_timestomp_truth.csv
python evaluate.py --events data/cross_source_demo.csv --truth data/cross_source_demo_truth.csv
python evaluate.py --inject-errors
```

## CSV columns required
`event_id`, `source_type`, `event_description`, `timestamp_original`, `timezone`  
Optional useful columns: `entity_key`, `notes`

Timezone examples: `+05:30`, `+00:00`, `-04:00`. Use `unknown` when the timezone is genuinely unknown; do not guess it.

## Honest project limitations
This is a rule-based prototype, not a complete forensic tool. Parsing a timestamp does not establish that it is accurate, and flags indicate records needing investigator review rather than proof of tampering. Direct raw disk/MFT binary extraction and external trusted time-anchor calibration remain future extensions.
