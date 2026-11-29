# HomeScope - Static Visualizations

These four figures summarize the cleaned King County sales data (21,596 sales, May 2014 - May 2015). They are made by `src/static_visualizations.py` and saved in `figures/`. To rebuild them, run this from the repository root after the data has been cleaned:

```bash
python src/static_visualizations.py
```

The interactive dashboard is for exploring the data. These figures are fixed images for the report and presentation, so each one shows a single main point, and the title states that point.

## Design choices used in every figure

- **Same region colors as the dashboard.** Regions use the Okabe-Ito color-blind-safe palette in every figure and in `dashboard/app.py`, so a region has the same color everywhere. Region names are also written next to the boxes and in the legend, so the charts can be read without telling colors apart.
- **Log price axis.** Sale prices are strongly right-skewed (see Figure 1). On a linear axis, the few multi-million-dollar homes push most of the data into a thin strip. A log axis spaces equal *percentage* differences equally, which matches how we analyze price in `reports/statistical_analysis.md` (log(price)). Tick labels are still in dollars so the axis is easy to read.
- **Medians over means.** Because of the skew, medians describe a "typical" home better than means do.
- **Plain styling.** Light grid lines, no top or right borders, and each figure has a caption explaining how to read it.

---

## 1. Price distribution - `figures/price_distribution.png`

![Price distribution](../figures/price_distribution.png)

**What it shows.** A histogram of every sale price on a log axis. The shaded band marks the middle 90% of sales (about **$210K to $1.16M**). Solid and dashed lines mark the **median ($450K)** and **mean ($540K)**.

**Why this chart.** A histogram is the standard way to show how one numeric variable is spread out. It shows the main point here: most homes sit in a fairly narrow range, and a long right tail of expensive homes (about 6.8% sold for over $1M) pulls the mean about $90K above the median. This is why the project uses medians and log(price) throughout. The statistical analysis already has a side-by-side raw vs. log histogram. This version is for a general audience, with labeled reference lines in dollars.

## 2. Price by region - `figures/price_by_region.png`

![Price by region](../figures/price_by_region.png)

**What it shows.** One horizontal box plot for each of the five regions, sorted by median price. The box covers the middle 50% of sales, the dark line is the median, and the whiskers run from the 5th to the 95th percentile. The number of sales in each region is shown under its name.

| Region | Median | Middle 50% |
|---|---|---|
| Eastside | $654K | $500K - $851K |
| Seattle | $495K | $375K - $665K |
| North King | $466K | $375K - $600K |
| Rural / East County | $420K | $309K - $539K |
| South King | $300K | $245K - $380K |

**Why this chart.** Box plots compare both the typical price *and* the spread of several groups in a small space, which a bar chart of medians cannot do. Horizontal boxes leave room for the region names. Using 5th-95th percentile whiskers and hiding individual outlier dots keeps the few extreme sales from taking over the plot. The main takeaway: Eastside's median is a little over **2x** South King's, and the two middle-50% ranges barely overlap. This is a **raw** comparison. The regression in `reports/statistical_analysis.md` shows that much of the Eastside-Seattle gap goes away once home size and grade are taken into account.

## 3. Price vs. living area - `figures/price_vs_living_area.png`

![Price vs living area](../figures/price_vs_living_area.png)

**What it shows.** How sale price relates to living area, with both axes on a log scale. Each hexagon is shaded by how many homes fall in it. The black line is a least-squares fit of log(price) on log(sqft_living). Its slope is **0.84**, so a home with 10% more living area sells for about **8% more**, on average (r = 0.67).

**Why this chart.** Living area is the strongest continuous predictor of price, and a scatter plot is the natural way to show the relationship between two numeric variables. With more than 21,000 points, an ordinary scatter plot turns into a solid blob that hides where most homes are. A **hexbin** density plot fixes this by showing where the homes cluster. Log axes turn the curved relationship into a roughly straight line, and the slope can be read directly as "% change in price per % change in size". The wide vertical spread at every size is also a finding: among homes of about 2,000 sq ft, the 95th-percentile price is roughly 3x the 5th-percentile price. That is why the estimator also uses location and grade.

## 4. Median price by ZIP code - `figures/median_price_by_zip.png`

![Median price by ZIP](../figures/median_price_by_zip.png)

**What it shows.** The median sale price for all **70 ZIP codes**, sorted from highest to lowest and colored by region. The dashed line marks the county median ($450K). Only the five highest and five lowest bars have value labels.

**Why this chart.** Region (Figure 2) is a broad grouping. This chart shows the ZIP-level detail inside it, which is also the level at which the dashboard's estimator adjusts for location. A sorted horizontal bar chart is the easiest way to rank 70 named categories: every ZIP and city name can be read, and the bar lengths are easy to compare. Coloring by region shows two patterns:

- Median prices range about **8x**, from $235K (98002 Auburn, 98168 Tukwila) to $1.89M (98039 Medina).
- Every South King ZIP is below the county median, and 14 of the 15 Eastside ZIPs are above it. Seattle ZIPs are spread across almost the whole range, from 98112 ($915K) down to 98178 Skyway ($278K). A single "Seattle" average hides that spread.

Medina's median is based on only 50 sales, the fewest of any ZIP, so it is less certain than the others. The caption says so.

---

## How these figures relate to the rest of the project

- `figures/stats/` holds diagnostic plots made by `src/statistical_analysis.py` (correlation heatmap, regression residuals, and so on) that back up the statistical tests.
- `figures/` (this report) holds presentation figures for describing the data to a general audience.
