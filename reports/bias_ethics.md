# HomeScope - Bias, Ethics and Model Limitations

This report covers what the HomeScope data and price estimator can and cannot tell a user, where the estimator is less accurate, and the fairness questions that come up when location strongly affects a predicted home value.

The error numbers come from `src/bias_ethics_analysis.py`. That script refits the dashboard estimator on the same 80/20 split by parcel used in `src/statistical_analysis.py`, then scores the 4,311 held-out test sales. Its tables are in `reports/tables/estimator_bias_*.csv`. Run it from the repository root:

```bash
python src/bias_ethics_analysis.py
```

**How to read the error columns.** *Median % error* is the typical size of a miss: 10% means half of estimates are within 10% of the real price. *Median signed error* shows direction: a positive value means the model usually **over**-estimates that group, and a negative value means it usually **under**-estimates it. *Off by more than 20%* is the share of homes with a large miss.

---

## 1. Limits of the data itself

### Only King County, Washington

All 21,596 sales are from one county. The price patterns (Eastside premium, waterfront premium, how much an extra square foot adds) describe this one housing market. Prices in other counties, other states, or rural markets with very different housing can behave differently. The estimator should not be used for homes outside King County, and the dashboard only offers King County ZIP codes for that reason.

### Only sales from May 2014 to May 2015

The data covers about 12 months of sales. As a result:

- **Predictions are 2014-15 sale prices, not today's values.** The Seattle-area market has changed a lot since 2015. An estimate from HomeScope says what a similar home sold for *then*. It is not what the home is worth now, and there is no inflation or market adjustment.
- **One year is a single market condition.** We cannot see how the relationships would shift in a slower market, a downturn, or a period with very different interest rates.
- **The estimator ignores the sale date inside the year.** The model has no month or date term, so a sale in May 2014 and one in May 2015 with the same features get the same estimate.

### Limits of historical housing data in general

- **Only homes that sold are included.** Homes that did not sell in this year are missing, and sold homes may differ from the rest of the housing stock, for example if certain kinds of homes are listed more often.
- **Past prices carry past conditions.** Sale prices reflect history: which neighborhoods received investment, where people were allowed or able to buy, and lending and zoning decisions made over decades. A model trained on these prices learns those patterns as if they were simply "the value of location". (See Section 3.)
- **The ratings are subjective.** `grade`, `condition` and `view` are assessor ratings, not objective measurements. If ratings are applied inconsistently across neighborhoods, that inconsistency flows straight into the estimate.
- **Some data quality issues remain.** We removed records that were clearly impossible (for example, 0 bedrooms or the 33-bedroom / 1,620 sq ft home) and flagged price outliers. We cannot verify every remaining record (see `reports/data_cleaning_report.md`).

## 2. What the model leaves out

The estimator is a linear regression on log(price). It uses living area, lot size, bedrooms, bathrooms, floors, grade, condition, view, waterfront, age, renovation, basement, and a separate adjustment for each ZIP code. Many things that affect what a home sells for are **not** in the data:

- interior finishes, layout, recent upgrades that were never recorded as a "renovation", and maintenance problems;
- exact location inside a ZIP code: the street, noise, distance to transit, slope, and lot shape;
- school assignment, commute times, and access to parks and shops;
- how the sale happened: bidding wars, sales between relatives, distressed sales, and seller concessions;
- market timing within the year (see above).

Because the ZIP adjustment covers whole ZIP codes, the model assumes every home in a ZIP gets the same location premium. That works best in ZIPs where homes are fairly similar, and worst in ZIPs that mix very different neighborhoods.

The coefficients are **associations, not causes**. For example, the model's waterfront premium means waterfront homes sold for more after accounting for the other variables. It does not mean that adding water access to a given home would raise its price by that amount.

## 3. Location, socioeconomic differences and fairness

### Location has a very large effect

The ZIP adjustment is one of the strongest parts of the model. Holding every other feature fixed, the **same home** is estimated to sell for about **3.9x** more in the highest-adjustment ZIP (98039 Medina) than in the lowest (98023 Federal Way) (`reports/tables/zip_effect_range.csv`). The dashboard's "same home in other ZIP codes" view makes this visible on purpose.

The raw data shows the same pattern. Median prices range about 8x across ZIP codes, every South King ZIP sells below the county median, and nearly every Eastside ZIP sells above it (`figures/median_price_by_zip.png`).

### What a ZIP code effect actually captures

A ZIP code adjustment is not a measure of "how nice the place is". It absorbs **everything** that differs between ZIP codes and is not already in the model. That includes amenities such as schools, views, and job access, but also **income, wealth, and the racial and ethnic makeup of neighborhoods**. Those are tied to King County's history of segregation, including racially restrictive covenants and mid-century mortgage lending maps that rated some neighborhoods as "hazardous" for lending. HomeScope does not use race or income as inputs. ZIP code can still act as a **proxy** for them, so the model can repeat historical inequality without any variable explicitly measuring it.

This matters because of how a tool like this could be used:

- **Valuation is circular.** If lower-priced areas are estimated to be worth less *because* they sold for less in the past, an estimator used in lending, insurance, or listing decisions can keep those gaps in place.
- **The model cannot explain the gaps.** The estimator shows *that* a ZIP code sells for less, not *why*. A user should not read a low ZIP adjustment as a judgment of the neighborhood or the people who live there.
- **Our regions are broad labels.** "South King" or "Seattle" each contain very different neighborhoods. A group average can hide large differences inside it.

### What the project does about it

- The dashboard estimator is labeled as a historical, educational estimate, and it shows an 80% range instead of only a single number.
- The ZIP comparison view shows location effects openly instead of hiding them inside one number.
- Error by region is shown in the dashboard, so users can see where the model is less reliable.
- This report documents the limitations below so the estimates are not over-trusted.

## 4. Does the estimator work equally well for everyone?

Across the whole test set, the median error is **10.3%**, the median signed error is +0.8% (close to unbiased overall), and 22% of homes are off by more than 20%. Accuracy is **not** the same across groups.

### By region

| Region | Test homes | Median % error | Median signed error | Off by > 20% |
|---|---:|---:|---:|---:|
| Eastside | 1,021 | 9.9% | +1.8% | 18% |
| Seattle | 1,411 | **12.5%** | +0.3% | **28%** |
| North King | 348 | 9.4% | +0.6% | 16% |
| Rural / East County | 263 | 10.0% | +0.6% | 24% |
| South King | 1,268 | 9.0% | +0.6% | 21% |

Seattle has the largest errors: more than a quarter of Seattle homes are off by over 20%. Seattle ZIP codes mix very different housing (old and new homes, large lots and small ones, fast-changing and stable neighborhoods), and one adjustment per ZIP cannot capture all of it. The direction of error is similar in every region (each within about 2% of unbiased), so the region-level issue is mostly **reliability**, not systematic over- or under-valuation.

### By ZIP code

The least accurate ZIPs include **98118** (southeast Seattle; 23% median error, 58% of homes off by >20%, usually *over*-estimated by about 8%) and **98112** (Seattle; 20% median error). Several ZIPs have very few test homes (as few as 11), so ZIP-level figures are noisy and should be read only as warning signs (`reports/tables/estimator_bias_by_zip.csv`). A user in 98118 should trust a HomeScope estimate much less than a user in 98042 Kent, where the median error is under 6%.

### By price level

| Actual sale price | Test homes | Median % error | Median signed error | Off by > 20% |
|---|---:|---:|---:|---:|
| Lowest 20% | 885 | **12.8%** | **+6.9%** | **33%** |
| 20-40% | 841 | 8.5% | +2.1% | 18% |
| 40-60% | 869 | 9.7% | +1.3% | 20% |
| 60-80% | 854 | 9.4% | -1.8% | 16% |
| Top 20% | 862 | 12.1% | **-5.2%** | 24% |

The model **over-estimates the cheapest homes and under-estimates the most expensive ones**. Part of this is a statistical side effect: grouping homes by their *actual* price puts unusually cheap sales in the bottom group and unusually expensive sales in the top group, so any model that predicts toward the average will show this pattern. Even so, the result matters for fairness. In property-tax assessment, this same pattern (low-value homes valued too high relative to their price, high-value homes too low) is called **regressive** assessment, because owners of cheaper homes end up paying a larger share of their home's value. HomeScope is not an assessment tool, but anyone building one from data like this would need to test and correct for this pattern.

### By grade

Homes with **below-average grade (1-6)** and **luxury grade (11-13)** have the largest errors (about 15% median error, with 36-38% of homes off by more than 20%). Below-average homes are usually *under*-estimated by about 5%. Both groups are rarer in the training data, and they are the homes whose value depends most on things the data does not record, such as condition problems, land value, or custom features.

## 5. How the estimator should be used

The HomeScope estimator is an **educational estimate** of what a home with given features might have sold for in King County in 2014-15. It is **not**:

- an appraisal, a broker's price opinion, or a property-tax assessment;
- a current market value;
- an input for lending, insurance, rental, or any other decision about a real person or property.

A typical estimate is off by about 10%, and for some groups (Seattle, the cheapest and most expensive homes, unusual grades) one in three or four estimates is off by more than 20%. For a real decision, use a licensed appraiser or recent comparable sales.

## 6. What could be improved

- Add a sale-date term (or adjust to a price index) so estimates account for market movement within the year.
- Use finer location data (neighborhood, census tract, or a smooth map of latitude and longitude) instead of whole-ZIP adjustments, to reduce errors in mixed ZIPs like 98118.
- Make the dashboard's 80% prediction range depend on the group. Right now it is the same width everywhere, even though Seattle and the cheapest and most expensive homes have noticeably larger errors.
- Report and monitor error by group whenever the model is retrained, including signed error, not just overall accuracy.
- Add data on neighborhood demographics *only* for auditing purposes, to check directly whether errors differ by neighborhood income or race. These would not be used as model inputs.
