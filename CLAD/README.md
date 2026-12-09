# CLAD — Cross-Layer Anomaly Detection in Digital Payments

**CLAD** is a modular, multi-layer fraud detection system for digital payments covering **Authorised Push Payment (APP) scams**, **Account Takeover (ATO)**, and **Synthetic Identity fraud**, unified behind a calibration-aware **Decision Gate** that returns strictly `ALLOW` or `WARN` (never auto-blocking).

## Repository Layout

```text
CLAD/
├── README.md
├── requirements.txt
├── .env.example
├── CONTRACT.md
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── models/
│   ├── app/
│   ├── ato/
│   ├── synthetic_identity/
│   └── unified/
├── src/
│   ├── contracts.py
│   ├── data/generator.py
│   ├── features/engineering.py
│   ├── app_detection/{chatbot.py,detector.py}
│   ├── ato_detection/{model.py,detector.py}
│   ├── synthetic_identity/detector.py
│   ├── decision_gate/gate.py
│   ├── explainability/shap_explainer.py
│   ├── audit/logger.py
│   └── api/app.py
├── evaluation/evaluate.py
├── notebooks/01_clad_experiments.ipynb
├── tests/{test_clad.py,test_stdlib_verify.py}
└── docs/{ARCHITECTURE.md,RESEARCH_METHODOLOGY.md}
```

## Quickstart (Python Backend & Training)

```bash
cd CLAD
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate synthetic dataset (~65,300 rows, seed 42)
python -m src.data.generator

# 2. Train all 3 modules + Unified Stacker & run 3-seed evaluation
python -m evaluation.evaluate --seeds 42 43 44 --out evaluation/results

# 3. Run automated test suite
pytest tests/ -v

# 4. Launch FastAPI backend
uvicorn src.api.app:app --reload --port 8001
```

## Live Web Preview (Node/Express + React)

From the workspace root:

```bash
npm install
npm run dev
```

The interactive payment simulator, consent-based APP chatbot, live `/api/score` and `/api/score_all` scoring engine, and research dashboard run on `http://localhost:3000`.
