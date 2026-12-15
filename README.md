# Road Risk Lab — Road Accident Risk Prediction

**DEPI | Digital Egypt Pioneers Initiative | AI & Data Science**

An experimental supervised binary classification and risk-ranking project for police-reported injury collisions on major road segments in Great Britain (2021–2025). The unit of analysis is a road segment × hour.

## Project workflow

1. Data integration: combine collision records, road geometries, traffic observations and historical weather.
2. Integration validation: apply stricter spatial matching and quarantine uncertain labels.
3. Experimental modeling: test a limited M25 pilot.
4. Large-scale modeling: sample the annual road-hour universe and evaluate temporal and spatial generalization.
5. Advanced optimization: add historical collision features, compare model configurations, calibrate scores and select alert thresholds.

## Data sources

- [DfT STATS19 road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data)
- [DfT traffic downloads: MRDB, count points, AADF and raw counts](https://roadtraffic.dft.gov.uk/downloads)
- [Open-Meteo historical weather API (ERA5)](https://open-meteo.com/en/docs/historical-weather-api)

Large raw datasets may be excluded from Git. Download them from the official sources to reproduce data integration.

## Results

| Metric | Reported result |
|---|---:|
| Original collision records | 513,801 |
| Sampled road-hours | 1,081,395 |
| Positive road-hours | 89,274 |
| Final model | CatBoost, depth 6 |
| Final features | 16 |
| Test ROC-AUC | 83.60% |
| Weighted accuracy | 91.21% |
| Balanced accuracy | 71.20% |
| Recall | 51.19% |
| Average precision lift | 13.15× |

Threshold-dependent metrics use the validation-selected 10% alert-budget policy. Training: 2021–2023; validation: 2024; test: 2025. The final model uses geography, road attributes, calendar features and historical collision features; not weather, traffic volume or speed limits.

## Repository structure

- `notebooks/`: five stages of data engineering and modeling.
- `data/`: data inputs and intermediate outputs, where available.
- `model/ui_bundle/`: exported model, metadata, evaluation reports and test rows.
- `app/`: Plotly Dash dashboard.

## Run locally

From the repository root, create and activate a Python virtual environment and install dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app/app.py
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python app/app.py
```

Open http://127.0.0.1:8050 . Ensure the exported files in `model/ui_bundle/` are present. To reproduce training, obtain the raw datasets and execute the five notebooks in order.

## Dashboard

Overview, model comparison, road risk simulator, recorded case testing, evaluation lab and methodology.

## Limitations

This is experimental research, not a validated operational collision probability or navigation system. Candidate negatives are unverified; spatial matching is not independently validated. Scores and weighted metrics depend on sampling and labeling assumptions. Low precision and limited external-feature coverage require further investigation before deployment.
