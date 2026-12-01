# HomeScope: House Price Explorer and Estimator

**Team:** Kristy Chan and Bhoomika Gupta

HomeScope is our CS133 final project using King County, Washington home sales from May 2014 to May 2015. The goal is to make the housing data easier to explore and to see how features such as location, living area, grade, waterfront access, and renovation relate to sale price.

The project includes a reproducible cleaning pipeline, statistical analysis, and an interactive Streamlit dashboard with a price estimator.

## Bhoomika's project components

For the final project, Bhoomika worked on these three rubric components:

1. **Data Preparation** - cleaning the raw housing data, checking data quality, documenting cleaning choices, and creating analysis-ready features.
2. **Statistical Analysis** - descriptive statistics and multiple statistical tests to study price differences and relationships.
3. **Interactive Dashboard** - a Streamlit app for exploring sales, comparing ZIP codes, and estimating a home's historical sale price.

## Kristy's project components

1. **Static Visualization** - five presentation figures of price by region, price vs. living area, median price by ZIP code, price by construction grade, and the overall price distribution (`src/static_visualizations.py`). `reports/static_visualizations.md` explains each design choice and includes an accessibility check and a critique of what could be misleading in the charts.
2. **Bias / Ethics** - data and model limitations, location and fairness concerns, and how estimator error differs by region, ZIP code, price level and grade (`src/bias_ethics_analysis.py`, discussed in `reports/bias_ethics.md` and summarized in the dashboard's About tab).

## Dataset

The project uses the King County house sales dataset ([Kaggle: harlfoxem/housesalesprediction](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction)). The raw file contains 21,613 sales and 21 original columns. We keep the original file in `data/raw/` and generate the cleaned version in `data/clean/`.

The cleaning pipeline produces 21,596 usable sales. Important choices include:

- removing records with 0 bedrooms or 0 bathrooms;
- removing the known 33-bedroom / 1,620 sq ft record instead of guessing its correct value;
- keeping repeat sales because they are separate transactions, but flagging them;
- treating `yr_renovated = 0` as "never renovated";
- keeping legitimate expensive homes and flagging price outliers instead of deleting them;
- creating useful fields such as house age, price per square foot, season, grade band, city, and region.

A full explanation is generated in `reports/data_cleaning_report.md`.

## Statistical analysis

The analysis asks questions that are useful for understanding the dashboard and estimator, including:

- Which housing features have the strongest relationship with price?
- Are prices different across King County regions?
- How different are waterfront, renovated, and basement homes from other homes?
- Is housing grade distributed differently across regions?
- Does season have a meaningful relationship with sale price?
- Which effects remain after controlling for other housing characteristics?

Methods include descriptive statistics, Pearson/Spearman correlations, Welch's ANOVA, Welch's t-tests, a chi-square test, and multiple linear regression. Assumption checks and effect sizes are included where appropriate.

The generated write-up is in `reports/statistical_analysis.md` and supporting tables are in `reports/tables/`.

## Interactive dashboard

The Streamlit dashboard has five sections:

- **Overview:** summary metrics, map, monthly trend, and ZIP-level price summaries.
- **Explore:** interactive charts and filters for exploring the cleaned sales data.
- **Price estimator:** estimates a 2014-2015 sale price from user-selected home characteristics and shows similar real sales.
- **Compare ZIP codes:** compares selected ZIP codes side by side.
- **About & limitations:** explains the dataset, estimator accuracy, and important limitations.

The estimator is meant for this class project and historical exploration. It is not a current home appraisal.

## Folder structure

```text
cs133-homescope/
├── data/
│   ├── raw/kc_house_data.csv
│   ├── clean/kc_house_clean.csv
│   └── merged/
├── dashboard/
│   ├── app.py
│   └── model.json
├── figures/
│   ├── price_by_region.png
│   ├── price_vs_living_area.png
│   ├── median_price_by_zip.png
│   ├── price_distribution.png
│   ├── price_by_grade.png
│   └── stats/
├── notebooks/
│   └── homescope.ipynb
├── reports/
│   ├── bias_ethics.md
│   ├── final_report.md
│   ├── data_cleaning_report.md
│   ├── statistical_analysis.md
│   ├── static_visualizations.md
│   ├── interactive_dashboard.md
│   └── tables/
├── src/
│   ├── bias_ethics_analysis.py
│   ├── clean_data.py
│   ├── statistical_analysis.py
│   └── static_visualizations.py
├── tests/test_clean_data.py
├── run_project.py
├── requirements.txt
└── README.md
```

## How to run

Open a terminal in the repository root (the folder that contains this README).

### 1. Create a virtual environment (recommended)

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install packages

```bash
pip install -r requirements.txt
```

### 3. Rebuild and check the project

```bash
python run_project.py
```

This cleans the raw data, regenerates the statistical analysis/model, rebuilds the static figures, checks the estimator for bias, and runs the data tests. A successful run ends with `8 passed`.

You can also run the steps separately:

```bash
python src/clean_data.py
python src/statistical_analysis.py
python src/static_visualizations.py
python src/bias_ethics_analysis.py
python -m pytest -q
```

### Optional: run everything in a notebook

`notebooks/homescope.ipynb` runs the same steps as `run_project.py` (cleaning, statistical analysis, static figures, bias checks, and tests) one section at a time, with the tables and figures shown inline. It calls the functions in `src/`, so it always matches the scripts. It is saved with its outputs, so you can read it on GitHub without running it. To run it yourself, open it in any notebook editor, select the `.venv` Python as the kernel, and run all cells. If you don't have one, install Jupyter into the virtual environment and start it:

```bash
pip install notebook
jupyter notebook notebooks/homescope.ipynb
```

### 4. Start the dashboard

```bash
streamlit run dashboard/app.py
```

Streamlit will print a local address (usually `http://localhost:8501`). Open that address in your browser. The map is drawn from latitude/longitude directly, so the dashboard works offline. `reports/interactive_dashboard.md` describes each tab and what the interaction adds to the analysis.

## A few results from our analysis

- Grade and living area have the strongest simple relationships with sale price.
- Raw Eastside prices are about 35% higher than Seattle prices, but after controlling for size, grade, and other home features, the estimated difference is much smaller (about 3%).
- Waterfront homes have a very large raw price difference. After controlling for other housing characteristics, the model still estimates a substantial waterfront premium.
- Season is statistically significant, but its effect is very small in practice.
- The dashboard estimator has a held-out log-price R² of about 0.88 and a median absolute percentage error of about 10%. This is useful for a class exploration tool, not a professional appraisal.

## Limitations

The data is historical (2014-2015), so the estimator should not be used as a current market valuation. Price relationships are associations and should not automatically be interpreted as causal effects. Location variables can also capture many neighborhood differences that are not directly represented in this dataset. These limitations should be kept in mind when interpreting both the statistical results and dashboard predictions. The estimator is also less accurate in Seattle and for the cheapest and most expensive homes. See `reports/bias_ethics.md` for the full bias and ethics analysis.
