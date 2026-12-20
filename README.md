# Netflix Release Trend Forecasting

A small end-to-end project for exploring Netflix title release patterns and forecasting annual title counts. It compares a persistence baseline with a regularized linear trend model, evaluates them on a chronological holdout, and creates forecasts and charts.

## Data and interpretation

The project uses `data/netflix_titles.csv` when supplied. The expected schema includes `release_year` and optionally `type`, as in the public Netflix titles dataset. This dataset describes titles listed in a catalog snapshot; it does not represent Netflix's complete production pipeline or current catalog. The release years near the end of the snapshot may be incomplete, so forecasts are directional and should not be read as official Netflix plans.

If no data file is present, the app creates a clearly labeled synthetic demonstration series so the workflow can be explored. Replace it with real data before drawing conclusions.

## Run

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Place a CSV at `data/netflix_titles.csv`, or use **Upload CSV** in the app. The CSV must contain `release_year`; optional `type` enables movie/TV breakdowns. Outputs are saved in `outputs/`.

## Forecast workflow

1. Clean and aggregate release years into annual counts.
2. Engineer year index, lag, and rolling mean features.
3. Compare a naive last-year baseline with Ridge regression using a chronological holdout.
4. Refit the selected model and forecast a user-selected number of years.
5. Export historical counts, forecast intervals, model metrics, and a chart.

Intervals are approximate residual-based bands, not calibrated guarantees. The models are intentionally simple and should be compared with domain knowledge before operational use.
