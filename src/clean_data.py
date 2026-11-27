"""
HomeScope - Data Preparation Pipeline
=====================================

Turns the raw King County house sales file (data/raw/kc_house_data.csv,
21,613 rows x 21 columns, sales May 2014 - May 2015) into an analysis-ready
dataset (data/clean/kc_house_clean.csv).

Every cleaning decision is made in a numbered step below. Each step records
how many rows/values it touched in a cleaning log, and the log is written to
reports/data_cleaning_report.md so the decisions are documented and
reproducible.

Run from the repository root:
    python src/clean_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "kc_house_data.csv"
CLEAN_PATH = ROOT / "data" / "clean" / "kc_house_clean.csv"
REPORT_PATH = ROOT / "reports" / "data_cleaning_report.md"
LOG_PATH = ROOT / "reports" / "cleaning_log.json"

# Approximate bounding box for King County, WA (used for a sanity check).
KC_LAT = (47.08, 47.78)
KC_LONG = (-122.54, -121.06)

# USPS primary city for each King County ZIP code in the data, plus a broader
# region used for group comparisons. Seattle ZIPs that the USPS assigns to
# neighbouring cities (Burien, Shoreline, Tukwila, etc.) are labelled with
# those cities.
ZIP_INFO = {
    "98001": ("Auburn", "South King"), "98002": ("Auburn", "South King"),
    "98003": ("Federal Way", "South King"), "98004": ("Bellevue", "Eastside"),
    "98005": ("Bellevue", "Eastside"), "98006": ("Bellevue", "Eastside"),
    "98007": ("Bellevue", "Eastside"), "98008": ("Bellevue", "Eastside"),
    "98010": ("Black Diamond", "Rural / East County"),
    "98011": ("Bothell", "North King"), "98014": ("Carnation", "Rural / East County"),
    "98019": ("Duvall", "Rural / East County"), "98022": ("Enumclaw", "Rural / East County"),
    "98023": ("Federal Way", "South King"), "98024": ("Fall City", "Rural / East County"),
    "98027": ("Issaquah", "Eastside"), "98028": ("Kenmore", "North King"),
    "98029": ("Issaquah", "Eastside"), "98030": ("Kent", "South King"),
    "98031": ("Kent", "South King"), "98032": ("Kent", "South King"),
    "98033": ("Kirkland", "Eastside"), "98034": ("Kirkland", "Eastside"),
    "98038": ("Maple Valley", "South King"), "98039": ("Medina", "Eastside"),
    "98040": ("Mercer Island", "Eastside"), "98042": ("Kent", "South King"),
    "98045": ("North Bend", "Rural / East County"), "98052": ("Redmond", "Eastside"),
    "98053": ("Redmond", "Eastside"), "98055": ("Renton", "South King"),
    "98056": ("Renton", "South King"), "98058": ("Renton", "South King"),
    "98059": ("Renton", "South King"), "98065": ("Snoqualmie", "Rural / East County"),
    "98070": ("Vashon", "Rural / East County"), "98072": ("Woodinville", "North King"),
    "98074": ("Sammamish", "Eastside"), "98075": ("Sammamish", "Eastside"),
    "98077": ("Woodinville", "North King"), "98092": ("Auburn", "South King"),
    "98146": ("Burien", "South King"), "98148": ("Burien", "South King"),
    "98155": ("Shoreline", "North King"), "98166": ("Burien", "South King"),
    "98168": ("Tukwila", "South King"), "98177": ("Shoreline", "North King"),
    "98178": ("Seattle (Skyway)", "Seattle"), "98188": ("SeaTac", "South King"),
    "98198": ("Des Moines", "South King"),
}
# Every other 981xx ZIP in the file is within Seattle city limits.


class CleaningLog:
    """Collects a record of each cleaning step for the report."""

    def __init__(self) -> None:
        self.steps: list[dict] = []

    def add(self, step: str, decision: str, rationale: str, affected: int,
            rows_after: int) -> None:
        self.steps.append(dict(step=step, decision=decision, rationale=rationale,
                               affected=int(affected), rows_after=int(rows_after)))
        print(f"[{len(self.steps):02d}] {step}: {affected} affected -> {rows_after} rows")


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    # id and zipcode are identifiers, not numbers: read as strings so leading
    # zeros are preserved and nobody accidentally averages them.
    return pd.read_csv(path, dtype={"id": str, "zipcode": str})


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-column quality profile (type, missing, zeros, range)."""
    rows = []
    for col in df.columns:
        s = df[col]
        num = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "zeros": int((s == 0).sum()) if num else 0,
            "unique": int(s.nunique()),
            "min": s.min() if num else "",
            "max": s.max() if num else "",
        })
    return pd.DataFrame(rows)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningLog]:
    log = CleaningLog()
    df = raw.copy()
    n = len(df)
    log.add("Load raw data", f"Read {n:,} rows x {raw.shape[1]} columns; `id` and "
            "`zipcode` read as text", "Identifiers should not be treated as numbers",
            0, n)

    # 1. Types ----------------------------------------------------------------
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%S")
    df["floors"] = df["floors"].astype(float)
    log.add("Parse dates", "Converted `date` from '20141013T000000' strings to "
            "real dates", "Needed for sale month/season and house-age features",
            n, len(df))

    # 2. Exact duplicate rows -------------------------------------------------
    dup = df.duplicated()
    df = df[~dup]
    log.add("Remove exact duplicate rows", "Dropped rows identical in every column",
            "A copy of the same record would double-count a sale", dup.sum(), len(df))

    # 3. Repeat sales (same id, different date) -------------------------------
    counts = df.groupby("id")["id"].transform("size")
    df["sale_count"] = counts
    df["is_repeat_sale"] = counts > 1
    log.add("Flag repeat sales", "Kept houses sold more than once in the year, "
            "added `sale_count` and `is_repeat_sale`",
            "They are genuine separate transactions (different dates and usually "
            "prices), so dropping them would lose real data; the flag lets later "
            "analysis account for non-independence", int(df["is_repeat_sale"].sum()),
            len(df))

    # 4. Missing values -------------------------------------------------------
    explicit_na = int(df.isna().sum().sum())
    log.add("Check explicit missing values", "No NaN/blank cells found; no imputation "
            "needed", "Missing data in this file is hidden as zeros instead (next steps)",
            explicit_na, len(df))

    # 5. Hidden missing: 0 bedrooms or 0 bathrooms ----------------------------
    bad_rooms = (df["bedrooms"] == 0) | (df["bathrooms"] == 0)
    df = df[~bad_rooms]
    log.add("Remove homes with 0 bedrooms or 0 bathrooms", "Dropped these rows",
            "A sold single-family home with no bedroom or bathroom is a recording "
            "gap, not a real value. Too few rows to justify imputation", bad_rooms.sum(),
            len(df))

    # 6. Impossible bedroom counts --------------------------------------------
    # Less than ~150 sq ft of living space per bedroom is not physically
    # plausible (the 33-bedroom, 1,620 sq ft, 1.75 bath house is the classic
    # typo in this dataset).
    sqft_per_bed = df["sqft_living"] / df["bedrooms"]
    implausible = sqft_per_bed < 150
    df = df[~implausible]
    log.add("Remove implausible bedroom counts", "Dropped rows with < 150 sq ft of "
            "living area per bedroom", "Includes the 33-bedroom / 1,620 sq ft record, "
            "almost certainly a typo for 3. We drop instead of guessing the true value",
            implausible.sum(), len(df))

    # 7. yr_renovated: 0 means "never renovated" ------------------------------
    never = df["yr_renovated"] == 0
    df["was_renovated"] = ~never
    df["yr_renovated"] = df["yr_renovated"].where(~never, np.nan)
    log.add("Recode yr_renovated", "0 -> missing (NaN) and new boolean "
            "`was_renovated`", "Year 0 is a placeholder; averaging it would be "
            "meaningless", never.sum(), len(df))

    # 8. Logical consistency checks -------------------------------------------
    area_mismatch = (df["sqft_above"] + df["sqft_basement"]) != df["sqft_living"]
    reno_before_built = df["yr_renovated"] < df["yr_built"]
    bad = area_mismatch | reno_before_built
    df = df[~bad]
    log.add("Consistency checks", "Verified sqft_above + sqft_basement = sqft_living "
            "and renovation year >= build year; removed violations",
            "Internal contradictions signal data-entry errors", bad.sum(), len(df))

    sold_before_built = df["date"].dt.year < df["yr_built"]
    log.add("Pre-construction sales", "Kept homes sold the year before they were "
            "finished; their age is set to 0", "Normal for new construction sold "
            "off-plan, not an error", sold_before_built.sum(), len(df))

    # 9. Geographic sanity ----------------------------------------------------
    outside = ~(df["lat"].between(*KC_LAT) & df["long"].between(*KC_LONG))
    df = df[~outside]
    log.add("Coordinate check", "Dropped points outside King County's bounding box",
            "Bad coordinates would put houses in the wrong place on the map",
            outside.sum(), len(df))

    # 10. Price outliers: flag, do not delete ---------------------------------
    logp = np.log(df["price"])
    q1, q3 = logp.quantile([0.25, 0.75])
    iqr = q3 - q1
    out = (logp < q1 - 1.5 * iqr) | (logp > q3 + 1.5 * iqr)
    df["price_outlier"] = out
    log.add("Flag price outliers", "Flagged sales outside 1.5 x IQR of log(price) "
            "as `price_outlier`, but kept them", "Luxury and waterfront homes are "
            "real sales. Flagging lets analyses run with and without them",
            out.sum(), len(df))

    # 11. Feature engineering -------------------------------------------------
    df = add_features(df)
    log.add("Feature engineering", "Added log price, price per sq ft, age, years "
            "since update, sale month/season, basement flag, grade band, city and "
            "region", "See data dictionary in reports/data_cleaning_report.md",
            len(df), len(df))

    return df.reset_index(drop=True), log


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_price"] = np.log(df["price"])
    df["price_per_sqft"] = (df["price"] / df["sqft_living"]).round(2)
    df["sale_year"] = df["date"].dt.year
    df["sale_month"] = df["date"].dt.month
    df["sale_ym"] = df["date"].dt.to_period("M").astype(str)
    df["season"] = df["sale_month"].map({12: "Winter", 1: "Winter", 2: "Winter",
                                         3: "Spring", 4: "Spring", 5: "Spring",
                                         6: "Summer", 7: "Summer", 8: "Summer",
                                         9: "Fall", 10: "Fall", 11: "Fall"})
    df["house_age"] = (df["sale_year"] - df["yr_built"]).clip(lower=0)
    last_update = df["yr_renovated"].fillna(df["yr_built"])
    df["years_since_update"] = (df["sale_year"] - last_update).clip(lower=0)
    df["has_basement"] = df["sqft_basement"] > 0
    df["waterfront"] = df["waterfront"].astype(bool)
    df["grade_band"] = pd.cut(df["grade"], bins=[0, 6, 8, 10, 13],
                              labels=["Below average (1-6)", "Average (7-8)",
                                      "Good (9-10)", "Luxury (11-13)"])
    df["city"] = df["zipcode"].map(lambda z: ZIP_INFO.get(z, ("Seattle", "Seattle"))[0])
    df["region"] = df["zipcode"].map(lambda z: ZIP_INFO.get(z, ("Seattle", "Seattle"))[1])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df


DATA_DICTIONARY = [
    ("id", "text", "King County parcel id (repeats for repeat sales)"),
    ("date", "date", "Sale date (YYYY-MM-DD)"),
    ("price", "USD", "Sale price"),
    ("bedrooms / bathrooms", "count", "Bathrooms: 0.5 = toilet+sink, 0.75 = with shower"),
    ("sqft_living / sqft_lot", "sq ft", "Interior living area / land area"),
    ("sqft_above / sqft_basement", "sq ft", "Living area above ground / in basement"),
    ("floors", "count", "Number of levels (1.5 = partial upper floor)"),
    ("waterfront", "bool", "On the water"),
    ("view", "0-4", "Quality of view"),
    ("condition", "1-5", "Overall condition (3 = average)"),
    ("grade", "1-13", "County construction/design grade (7 = average)"),
    ("yr_built / yr_renovated", "year", "yr_renovated is blank if never renovated"),
    ("zipcode, lat, long", "", "Location"),
    ("sqft_living15 / sqft_lot15", "sq ft", "Average for the 15 nearest neighbours"),
    ("sale_count, is_repeat_sale", "", "How many times the parcel sold in the period"),
    ("was_renovated", "bool", "Ever renovated"),
    ("price_outlier", "bool", "Outside 1.5 x IQR of log price (kept)"),
    ("log_price", "log USD", "Natural log of price; used for modelling/tests"),
    ("price_per_sqft", "USD", "price / sqft_living"),
    ("sale_year, sale_month, sale_ym, season", "", "Sale timing"),
    ("house_age", "years", "Sale year - year built (min 0)"),
    ("years_since_update", "years", "Since renovation, or since built if never renovated"),
    ("has_basement", "bool", "sqft_basement > 0"),
    ("grade_band", "category", "Grade grouped into 4 bands"),
    ("city, region", "category", "USPS city for the ZIP and broad region"),
]


def write_report(raw: pd.DataFrame, df: pd.DataFrame, log: CleaningLog) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    before = profile(raw)
    lines = [
        "# HomeScope - Data Cleaning Report",
        "",
        "_Generated automatically by `src/clean_data.py`. Re-run the script to "
        "regenerate this file._",
        "",
        "## Summary",
        "",
        f"- **Source:** King County House Sales (Kaggle, harlfoxem/housesalesprediction), "
        f"sales from {raw['date'].min()[:8]} to {raw['date'].max()[:8]}",
        f"- **Raw:** {len(raw):,} rows x {raw.shape[1]} columns",
        f"- **Clean:** {len(df):,} rows x {df.shape[1]} columns "
        f"({len(raw) - len(df)} rows removed, {(len(raw) - len(df)) / len(raw):.2%})",
        f"- **Output:** `data/clean/kc_house_clean.csv`",
        "",
        "## Cleaning steps",
        "",
        "| # | Step | Decision | Why | Rows/values affected | Rows after |",
        "|---|------|----------|-----|---------------------:|-----------:|",
    ]
    for i, s in enumerate(log.steps, 1):
        lines.append(f"| {i} | {s['step']} | {s['decision']} | {s['rationale']} | "
                     f"{s['affected']:,} | {s['rows_after']:,} |")
    lines += ["", "## Raw data quality profile", "",
              "Zeros are listed because in this dataset they often stand in for "
              "missing values.", "",
              "| Column | Type | Missing | Zeros | Unique | Min | Max |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for _, r in before.iterrows():
        mn = f"{r['min']:,.4g}" if r["min"] != "" else ""
        mx = f"{r['max']:,.4g}" if r["max"] != "" else ""
        lines.append(f"| {r['column']} | {r['dtype']} | {r['missing']} | {r['zeros']:,} "
                     f"| {r['unique']:,} | {mn} | {mx} |")
    lines += ["", "## Data dictionary (clean file)", "",
              "| Column | Unit | Meaning |", "|---|---|---|"]
    lines += [f"| {c} | {u} | {m} |" for c, u, m in DATA_DICTIONARY]
    lines += ["", "## Known limitations of the cleaned data", "",
              "- Sales cover only one year (2014-15); prices are not inflation-adjusted "
              "to today's market.",
              "- `grade`, `condition` and `view` are assessor judgements, not objective "
              "measurements.",
              "- City/region labels come from the USPS primary city of each ZIP code, "
              "which does not always match municipal boundaries.",
              "- Removed rows were dropped rather than imputed; "
              f"they make up {(len(raw) - len(df)) / len(raw):.2%} of the data, so the "
              "effect on results is negligible.",
              ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    LOG_PATH.write_text(json.dumps(log.steps, indent=2), encoding="utf-8")


def main() -> None:
    raw = load_raw()
    df, log = clean(raw)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    write_report(raw, df, log)
    print(f"\nSaved {len(df):,} rows -> {CLEAN_PATH.relative_to(ROOT)}")
    print(f"Report -> {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
