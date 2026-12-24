# ChurnGuard AI — Customer Churn Prediction

An explainable **Customer Churn Risk & Retention Intelligence** web application powered by **Logistic Regression** (`81.55%` accuracy) and Flask.

## Project Structure

- `app.py` — Flask web server and REST API (`/`, `/api/info`, `/api/predict`)
- `churn_engine.py` — Inference engine with per-feature log-odds impact breakdown and AI retention playbook
- `train.py` — Standalone Python training script (replaces Jupyter notebook)
- `templates/index.html` — Interactive ChurnGuard AI web UI
- `customer_churn_model.pkl`, `scaler.pkl`, `Churn_Modelling.csv` — Model artifacts and dataset

## Quick Start

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 app.py
```

Open `http://127.0.0.1:5002` in your browser (or press **F5** in VS Code).
