# HomeScope - Data Cleaning Report

_Generated automatically by `src/clean_data.py`. Re-run the script to regenerate this file._

## Summary

- **Source:** King County House Sales (Kaggle, harlfoxem/housesalesprediction), sales from 20140502 to 20150527
- **Raw:** 21,613 rows x 21 columns
- **Clean:** 21,596 rows x 37 columns (17 rows removed, 0.08%)
- **Output:** `data/clean/kc_house_clean.csv`

## Cleaning steps

| # | Step | Decision | Why | Rows/values affected | Rows after |
|---|------|----------|-----|---------------------:|-----------:|
| 1 | Load raw data | Read 21,613 rows x 21 columns; `id` and `zipcode` read as text | Identifiers should not be treated as numbers | 0 | 21,613 |
| 2 | Parse dates | Converted `date` from '20141013T000000' strings to real dates | Needed for sale month/season and house-age features | 21,613 | 21,613 |
| 3 | Remove exact duplicate rows | Dropped rows identical in every column | A copy of the same record would double-count a sale | 0 | 21,613 |
| 4 | Flag repeat sales | Kept houses sold more than once in the year, added `sale_count` and `is_repeat_sale` | They are genuine separate transactions (different dates and usually prices), so dropping them would lose real data; the flag lets later analysis account for non-independence | 353 | 21,613 |
| 5 | Check explicit missing values | No NaN/blank cells found; no imputation needed | Missing data in this file is hidden as zeros instead (next steps) | 0 | 21,613 |
| 6 | Remove homes with 0 bedrooms or 0 bathrooms | Dropped these rows | A sold single-family home with no bedroom or bathroom is a recording gap, not a real value. Too few rows to justify imputation | 16 | 21,597 |
| 7 | Remove implausible bedroom counts | Dropped rows with < 150 sq ft of living area per bedroom | Includes the 33-bedroom / 1,620 sq ft record, almost certainly a typo for 3. We drop instead of guessing the true value | 1 | 21,596 |
| 8 | Recode yr_renovated | 0 -> missing (NaN) and new boolean `was_renovated` | Year 0 is a placeholder; averaging it would be meaningless | 20,682 | 21,596 |
| 9 | Consistency checks | Verified sqft_above + sqft_basement = sqft_living and renovation year >= build year; removed violations | Internal contradictions signal data-entry errors | 0 | 21,596 |
| 10 | Pre-construction sales | Kept homes sold the year before they were finished; their age is set to 0 | Normal for new construction sold off-plan, not an error | 12 | 21,596 |
| 11 | Coordinate check | Dropped points outside King County's bounding box | Bad coordinates would put houses in the wrong place on the map | 0 | 21,596 |
| 12 | Flag price outliers | Flagged sales outside 1.5 x IQR of log(price) as `price_outlier`, but kept them | Luxury and waterfront homes are real sales. Flagging lets analyses run with and without them | 332 | 21,596 |
| 13 | Feature engineering | Added log price, price per sq ft, age, years since update, sale month/season, basement flag, grade band, city and region | See data dictionary in reports/data_cleaning_report.md | 21,596 | 21,596 |

## Raw data quality profile

Zeros are listed because in this dataset they often stand in for missing values.

| Column | Type | Missing | Zeros | Unique | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| id | object | 0 | 0 | 21,436 |  |  |
| date | object | 0 | 0 | 372 |  |  |
| price | float64 | 0 | 0 | 4,028 | 7.5e+04 | 7.7e+06 |
| bedrooms | int64 | 0 | 13 | 13 | 0 | 33 |
| bathrooms | float64 | 0 | 10 | 30 | 0 | 8 |
| sqft_living | int64 | 0 | 0 | 1,038 | 290 | 1.354e+04 |
| sqft_lot | int64 | 0 | 0 | 9,782 | 520 | 1.651e+06 |
| floors | float64 | 0 | 0 | 6 | 1 | 3.5 |
| waterfront | int64 | 0 | 21,450 | 2 | 0 | 1 |
| view | int64 | 0 | 19,489 | 5 | 0 | 4 |
| condition | int64 | 0 | 0 | 5 | 1 | 5 |
| grade | int64 | 0 | 0 | 12 | 1 | 13 |
| sqft_above | int64 | 0 | 0 | 946 | 290 | 9,410 |
| sqft_basement | int64 | 0 | 13,126 | 306 | 0 | 4,820 |
| yr_built | int64 | 0 | 0 | 116 | 1,900 | 2,015 |
| yr_renovated | int64 | 0 | 20,699 | 70 | 0 | 2,015 |
| zipcode | object | 0 | 0 | 70 |  |  |
| lat | float64 | 0 | 0 | 5,034 | 47.16 | 47.78 |
| long | float64 | 0 | 0 | 752 | -122.5 | -121.3 |
| sqft_living15 | int64 | 0 | 0 | 777 | 399 | 6,210 |
| sqft_lot15 | int64 | 0 | 0 | 8,689 | 651 | 8.712e+05 |

## Data dictionary (clean file)

| Column | Unit | Meaning |
|---|---|---|
| id | text | King County parcel id (repeats for repeat sales) |
| date | date | Sale date (YYYY-MM-DD) |
| price | USD | Sale price |
| bedrooms / bathrooms | count | Bathrooms: 0.5 = toilet+sink, 0.75 = with shower |
| sqft_living / sqft_lot | sq ft | Interior living area / land area |
| sqft_above / sqft_basement | sq ft | Living area above ground / in basement |
| floors | count | Number of levels (1.5 = partial upper floor) |
| waterfront | bool | On the water |
| view | 0-4 | Quality of view |
| condition | 1-5 | Overall condition (3 = average) |
| grade | 1-13 | County construction/design grade (7 = average) |
| yr_built / yr_renovated | year | yr_renovated is blank if never renovated |
| zipcode, lat, long |  | Location |
| sqft_living15 / sqft_lot15 | sq ft | Average for the 15 nearest neighbours |
| sale_count, is_repeat_sale |  | How many times the parcel sold in the period |
| was_renovated | bool | Ever renovated |
| price_outlier | bool | Outside 1.5 x IQR of log price (kept) |
| log_price | log USD | Natural log of price; used for modelling/tests |
| price_per_sqft | USD | price / sqft_living |
| sale_year, sale_month, sale_ym, season |  | Sale timing |
| house_age | years | Sale year - year built (min 0) |
| years_since_update | years | Since renovation, or since built if never renovated |
| has_basement | bool | sqft_basement > 0 |
| grade_band | category | Grade grouped into 4 bands |
| city, region | category | USPS city for the ZIP and broad region |

## Known limitations of the cleaned data

- Sales cover only one year (2014-15); prices are not inflation-adjusted to today's market.
- `grade`, `condition` and `view` are assessor judgements, not objective measurements.
- City/region labels come from the USPS primary city of each ZIP code, which does not always match municipal boundaries.
- Removed rows were dropped rather than imputed; they make up 0.08% of the data, so the effect on results is negligible.
