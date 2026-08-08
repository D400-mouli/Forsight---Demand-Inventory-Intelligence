# Project FORESIGHT — NorthBay Living

This workspace contains a reproducible end-to-end demand and inventory intelligence solution for NorthBay Living using Python, pandas, scikit-learn, Streamlit, and FastAPI.

## Structure
- data/raw/: mock CSV extracts
- src/: pipeline, modeling, dashboard, API code
- outputs/: generated datasets and model artifacts
- reports/: executive memo and deck outline

## Run
1. Install dependencies: pip install pandas numpy scikit-learn matplotlib seaborn streamlit fastapi uvicorn requests
2. Run the pipeline: python src/run_pipeline.py
3. Launch dashboard: streamlit run src/dashboard.py
4. Launch API: uvicorn src.api:app --reload
