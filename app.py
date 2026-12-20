from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from forecasting import evaluate, forecast, load_counts

st.set_page_config(page_title="Netflix Release Trend Forecast", page_icon="📈", layout="wide")
st.title("Netflix Release Trend Forecast")
st.caption("Explore annual release patterns, compare simple forecasting models, and project future counts.")

upload = st.sidebar.file_uploader("Upload Netflix titles CSV", type=["csv"])
horizon = st.sidebar.slider("Forecast years", 1, 10, 5)
holdout = st.sidebar.slider("Years held out for evaluation", 2, 10, 5)

try:
    if upload:
        raw = pd.read_csv(upload)
        if "release_year" not in [c.lower() for c in raw.columns]:
            st.error("CSV must contain a release_year column.")
            st.stop()
        # Normalize the expected column name for the shared loader.
        col = next(c for c in raw.columns if c.lower() == "release_year")
        raw = raw.rename(columns={col: "release_year"})
        temp = Path("work/upload.csv")
        temp.parent.mkdir(exist_ok=True)
        raw.to_csv(temp, index=False)
        counts, demo = load_counts(temp)
    else:
        counts, demo = load_counts()
except Exception as exc:
    st.error(str(exc))
    st.stop()

if demo:
    st.warning("Showing synthetic demonstration data. Upload a Netflix titles CSV to analyze real historical data.")
else:
    st.info("Counts reflect titles in the supplied catalog snapshot, grouped by release_year.")

try:
    prediction, metrics, winner = forecast(counts, horizon, holdout)
    check, validation, _ = evaluate(counts, holdout)
except Exception as exc:
    st.error(f"Could not build forecast: {exc}")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Titles in analyzed years", f"{int(counts['count'].sum()):,}")
c2.metric("Historical span", f"{int(counts.year.min())}–{int(counts.year.max())}")
c3.metric("Lowest holdout MAE", winner)

st.subheader("Historical releases and forecast")
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(counts.year, counts["count"], marker="o", markersize=3, label="Historical")
ax.plot(prediction.year, prediction.forecast, marker="o", linestyle="--", label="Forecast")
ax.fill_between(prediction.year, prediction.lower_95, prediction.upper_95, alpha=.18, label="Approx. 95% residual band")
ax.set(xlabel="Release year", ylabel="Number of titles", title="Netflix catalog titles by release year")
ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

left, right = st.columns(2)
with left:
    st.subheader("Forecast table")
    st.dataframe(prediction, use_container_width=True, hide_index=True)
with right:
    st.subheader("Chronological holdout accuracy")
    st.dataframe(metrics.round(2), use_container_width=True, hide_index=True)
    st.caption("MAE and RMSE are evaluated on the final historical years, which are not used to fit each model.")

st.subheader("Held-out years: actual vs predicted")
st.dataframe(validation.rename(columns={"year": "Year", "actual": "Actual titles",
                                         "ridge": "Ridge prediction", "baseline": "Last-year baseline"})
             .round(0), use_container_width=True, hide_index=True)
st.caption("These are the final historical years set aside for evaluation. Refresh the app to see this table if it was already open.")

out = Path("outputs")
out.mkdir(exist_ok=True)
counts.to_csv(out / "historical_release_counts.csv", index=False)
prediction.to_csv(out / "release_forecast.csv", index=False)
metrics.to_csv(out / "model_metrics.csv", index=False)
st.download_button("Download forecast CSV", prediction.to_csv(index=False), "release_forecast.csv", "text/csv")

with st.expander("How to read this forecast"):
    st.write("The model learns a broad trend from annual counts and recent lags. The baseline carries forward the previous year's count. The lower-MAE model is selected for the headline metric, while the displayed projection uses the Ridge model. The residual band is approximate; changing catalog coverage, incomplete recent years, and market shifts can make future results differ substantially.")
