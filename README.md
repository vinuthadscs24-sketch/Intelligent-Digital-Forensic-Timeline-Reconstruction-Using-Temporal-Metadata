# Digital Forensic Timeline Analysis — Prototype

## What it demonstrates
- Upload-first Streamlit dashboard with SHA-256 input file hashing for evidence traceability.
- Vectorized timestamp parsing and UTC conversion while preserving `timestamp_original` and `timestamp_local`.
- Flags missing timestamps, invalid timestamps, unknown timezones (never silently guessed), and embedded timezone mismatches.
- Rule-based temporal anomaly detection with confidence levels and rule IDs:
  - **Logged timestamp manipulation indicators** (e.g., Sysmon Event ID 2 creation-time-changed records).
  - **Ordering conflicts** (access or modification events preceding earliest recorded creation for the same `entity_key`, plus related creation events).
  - **Cross-source mismatches** (separating constant pairwise median clock drift across $\ge 3$ shared entities from isolated per-file anomalies).
  - **Duplicate candidates** (matching source, description, UTC timestamp, and entity).
- Interactive search/filtering, UTC and unverified local-time Plotly timelines, dedicated review queue, and CSV/Markdown report exports.
- **Constrained & verifiable LLM investigator brief** (`llm_summary.py`): summarizes *only* deterministic rule outputs (via Google Gemini API, OpenAI/local Ollama, or an offline deterministic template fallback) and automatically verifies every cited `event_id` and checks against overconfident tampering claims.
- Offline ground-truth evaluation (`evaluate.py`) and EVTX-to-CSV helper (`tools/evtx_to_csv.py`).

## Run on Windows
1. Install Python 3.10+ if it is not already installed.
2. Open a terminal in the project folder and run:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Open the local URL shown in the terminal (usually `http://localhost:8501`) and upload a CSV such as `data/sample_events.csv`, `data/evtx_timestomp.csv`, or `data/cross_source_demo.csv`.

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
This is a rule-based prototype, not a complete forensic tool. Parsing a timestamp does not establish that it is accurate, and flags indicate records needing investigator review rather than proof of tampering. Silent timestomping without corroborating audit logs or cross-source artifacts, NTFS `$STANDARD_INFORMATION` vs. `$FILE_NAME` extraction, and trusted time-anchor calibration require real multi-source forensic image ingestion (e.g., Plaso/log2timeline).
