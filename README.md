# Algae AI Biomass & Harvest Predictor (OD680)

Web-based predictive cultivation dashboard for *Desmodesmus maximus* photobioreactors and open ponds. Tracks $\text{OD}_{680}$ (680 nm), pH, nitrate, pineapple waste dosing, $\text{KNO}_3$, $\text{CO}_2$ buffering, and culture color indices in Google Sheets while forecasting next-day $\text{OD}_{680}$ and biomass harvest readiness.

## Features
- **Hybrid ML + Biological Guardrail Prediction:** Trains a `RandomForestRegressor` on daily $\text{OD}_{680}$ growth rate ($\Delta \text{OD}_{680} / \Delta \text{Day}$) and blends predictions with a pH/nitrate-aware biological fallback model.
- **Automated Decision Support:** Recommends $\text{KNO}_3$, pineapple carbon dosing, and $\text{CO}_2$ pulse control with harvest-ready overrides.
- **Image Color Feature Extraction:** Extracts RGB means, brightness, green index, excess green, and brown index via Pillow & NumPy.
- **Google Sheets Persistence:** Automatically creates and syncs container worksheets and Day 1 metadata in `Algae_Data_Master`.

## Local Setup
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
export GOOGLE_CREDENTIALS='<your-service-account-json>'
python app.py
