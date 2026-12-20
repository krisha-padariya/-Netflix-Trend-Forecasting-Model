from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def demo_data() -> pd.DataFrame:
    """Deterministic synthetic series, used only when no real CSV is supplied."""
    years = np.arange(1990, 2025)
    trend = 18 + 2.9 * (years - 1990)
    wave = 17 * np.sin((years - 1990) / 3.2) + 9 * np.cos((years - 1990) / 6.1)
    counts = np.maximum(1, np.round(trend + wave)).astype(int)
    return pd.DataFrame({"release_year": years, "count": counts})


def load_counts(file: str | Path | None = None) -> tuple[pd.DataFrame, bool]:
    path = Path(file) if file else Path("data/netflix_titles.csv")
    if not path.exists():
        return demo_data(), True
    raw = pd.read_csv(path)
    col = next((c for c in raw.columns if c.lower() == "release_year"), None)
    if col is None:
        raise ValueError("CSV must contain a release_year column.")
    years = pd.to_numeric(raw[col], errors="coerce").dropna().astype(int)
    years = years[(years >= 1900) & (years <= pd.Timestamp.now().year + 2)]
    counts = years.value_counts().sort_index().rename_axis("year").reset_index(name="count")
    if len(counts) < 10:
        raise ValueError("At least 10 distinct valid release years are needed.")
    return counts, False


def features(counts: pd.DataFrame) -> pd.DataFrame:
    d = counts.copy().sort_values("year").reset_index(drop=True)
    d["year_index"] = d["year"] - d["year"].min()
    d["lag1"] = d["count"].shift(1)
    d["rolling3"] = d["count"].shift(1).rolling(3, min_periods=1).mean()
    return d.dropna().reset_index(drop=True)


def evaluate(counts: pd.DataFrame, holdout: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    d = features(counts)
    holdout = max(2, min(holdout, len(d) // 3))
    train, test = d.iloc[:-holdout], d.iloc[-holdout:]
    cols = ["year_index", "lag1", "rolling3"]
    model = make_pipeline(StandardScaler(), Ridge(alpha=4.0))
    model.fit(train[cols], train["count"])
    pred = np.maximum(0, model.predict(test[cols]))
    base = test["lag1"].to_numpy()
    rows = []
    for name, values in [("Ridge trend + lag features", pred), ("Last-year baseline", base)]:
        rows.append({"model": name, "MAE": mean_absolute_error(test["count"], values),
                     "RMSE": mean_squared_error(test["count"], values) ** 0.5})
    metrics = pd.DataFrame(rows)
    winner = metrics.sort_values("MAE").iloc[0]["model"]
    compare = pd.DataFrame({"year": test["year"], "actual": test["count"], "ridge": pred, "baseline": base})
    return metrics, compare, winner


def forecast(counts: pd.DataFrame, horizon: int, holdout: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    metrics, _, winner = evaluate(counts, holdout)
    d = features(counts)
    cols = ["year_index", "lag1", "rolling3"]
    model = make_pipeline(StandardScaler(), Ridge(alpha=4.0))
    model.fit(d[cols], d["count"])
    residual = d["count"].to_numpy() - model.predict(d[cols])
    sigma = float(np.std(residual, ddof=1)) if len(residual) > 1 else 0.0
    history = counts.sort_values("year").reset_index(drop=True)
    values = history["count"].astype(float).tolist()
    last_year = int(history["year"].max())
    output = []
    for step in range(1, horizon + 1):
        year = last_year + step
        if winner == "Last-year baseline":
            estimate = values[-1]
        else:
            x = pd.DataFrame([{"year_index": year - int(history["year"].min()),
                               "lag1": values[-1], "rolling3": np.mean(values[-3:])}], columns=cols)
            estimate = max(0, float(model.predict(x)[0]))
        # Widen the residual band with lead time; rounded bounds are indicative only.
        spread = 1.96 * sigma * np.sqrt(step)
        output.append({"year": year, "forecast": round(estimate),
                       "lower_95": max(0, round(estimate - spread)), "upper_95": round(estimate + spread)})
        values.append(estimate)
    return pd.DataFrame(output), metrics, winner
