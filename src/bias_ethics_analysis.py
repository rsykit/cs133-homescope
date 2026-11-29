"""
HomeScope - Bias / Ethics Checks for the Price Estimator
========================================================

Rebuilds the dashboard estimator on the same 80/20 parcel split used by
src/statistical_analysis.py and checks whether its errors are spread evenly
across groups of homes. Writes these tables to reports/tables/:

  estimator_bias_by_region.csv       error and over/under-prediction by region
  estimator_bias_by_price_band.csv   ... by actual sale-price quintile
  estimator_bias_by_grade_band.csv   ... by King County assessor grade band
  estimator_bias_by_zip.csv          ... by ZIP code (small test samples!)
  zip_effect_range.csv               how much ZIP code alone moves the estimate

The numbers are discussed in reports/bias_ethics.md.

Columns:
  n              homes in the held-out test set
  median_ape     median absolute % error (0.10 = typically off by 10%)
  median_signed  median of (predicted / actual - 1); > 0 = over-estimates
  share_over_20  share of homes whose estimate is off by more than 20%

Run from the repository root (after src/clean_data.py):
    python src/bias_ethics_analysis.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from statistical_analysis import (ESTIMATOR_FORMULA, GRADE_ORDER, REGION_ORDER, ROOT, SEED,
                                  TABLES, load)

PRICE_BANDS = ["Lowest 20%", "20-40%", "40-60%", "60-80%", "Top 20%"]


def test_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Fit on the training parcels and predict the held-out ones (same split as the dashboard)."""
    rng = np.random.default_rng(SEED)
    ids = df["id"].unique()
    test_ids = set(rng.choice(ids, size=int(0.2 * len(ids)), replace=False))
    is_test = df["id"].isin(test_ids)
    train, test = df[~is_test], df[is_test].copy()
    m = smf.ols(ESTIMATOR_FORMULA, train).fit()
    test["pred"] = np.exp(m.predict(test)) * np.mean(np.exp(m.resid))
    test["signed"] = test["pred"] / test["price"] - 1
    test["ape"] = test["signed"].abs()
    test["price_band"] = pd.qcut(test["price"], 5, labels=PRICE_BANDS)
    return test


def error_table(test: pd.DataFrame, by: str, order=None) -> pd.DataFrame:
    t = test.groupby(by, observed=True).agg(
        n=("ape", "size"), median_ape=("ape", "median"), median_signed=("signed", "median"),
        share_over_20=("ape", lambda s: (s > 0.20).mean()))
    return t.reindex(order) if order is not None else t


def zip_effect_range(df: pd.DataFrame) -> pd.DataFrame:
    """Estimated price of one identical home in the cheapest vs most expensive ZIP adjustment."""
    m = smf.ols(ESTIMATOR_FORMULA, df).fit()
    fx = {"98001": 0.0}  # baseline ZIP
    fx.update({k[len("C(zipcode)[T."):-1]: v for k, v in m.params.items()
               if k.startswith("C(zipcode)[T.")})
    fx = pd.Series(fx).sort_values()
    city = df.groupby("zipcode")["city"].first()
    lo, hi = fx.index[0], fx.index[-1]
    return pd.DataFrame([
        dict(zipcode=lo, city=city[lo], log_effect=fx[lo], relative_to_cheapest=1.0),
        dict(zipcode=hi, city=city[hi], log_effect=fx[hi],
             relative_to_cheapest=float(np.exp(fx[hi] - fx[lo]))),
    ])


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load()
    test = test_predictions(df)
    zips = error_table(test, "zipcode").join(df.groupby("zipcode")[["city", "region"]].first())
    outputs = {
        "estimator_bias_by_region.csv": error_table(test, "region", REGION_ORDER),
        "estimator_bias_by_price_band.csv": error_table(test, "price_band", PRICE_BANDS),
        "estimator_bias_by_grade_band.csv": error_table(test, "grade_band", GRADE_ORDER),
        "estimator_bias_by_zip.csv": zips.sort_values("median_ape", ascending=False),
    }
    for name, table in outputs.items():
        table.round(4).to_csv(TABLES / name)
    zip_effect_range(df).round(4).to_csv(TABLES / "zip_effect_range.csv", index=False)
    for name in [*outputs, "zip_effect_range.csv"]:
        print(f"Table -> {(TABLES / name).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
