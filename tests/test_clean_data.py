from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clean_data import clean, load_raw


def cleaned_data():
    raw = load_raw(ROOT / "data" / "raw" / "kc_house_data.csv")
    clean_df, _ = clean(raw)
    return raw, clean_df


def test_expected_row_count():
    raw, df = cleaned_data()
    assert len(raw) == 21613
    assert len(df) == 21596


def test_zero_bedrooms_and_bathrooms_removed():
    _, df = cleaned_data()
    assert (df["bedrooms"] == 0).sum() == 0
    assert (df["bathrooms"] == 0).sum() == 0


def test_known_33_bedroom_record_removed():
    _, df = cleaned_data()
    assert not ((df["bedrooms"] == 33) & (df["sqft_living"] == 1620)).any()


def test_house_age_is_never_negative():
    _, df = cleaned_data()
    assert df["house_age"].min() >= 0


def test_repeat_sales_are_kept_and_flagged():
    _, df = cleaned_data()
    assert df["is_repeat_sale"].sum() == 353
    assert df.loc[df["is_repeat_sale"], "sale_count"].min() >= 2


def test_price_outliers_are_flagged_not_deleted():
    _, df = cleaned_data()
    assert df["price_outlier"].sum() == 332
    assert df["price"].max() > 7_000_000


def test_renovation_placeholder_is_replaced():
    _, df = cleaned_data()
    assert (df["yr_renovated"] == 0).sum() == 0
    assert df["yr_renovated"].isna().sum() == 20682


def test_columns_needed_by_analysis_and_dashboard_exist():
    _, df = cleaned_data()
    needed = {
        "log_price", "price_per_sqft", "house_age", "season", "has_basement",
        "grade_band", "city", "region", "price_outlier", "is_repeat_sale"
    }
    assert needed.issubset(df.columns)
