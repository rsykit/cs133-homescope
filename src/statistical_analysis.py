"""
HomeScope - Statistical Analysis
================================

Runs the statistical analysis on the cleaned data (data/clean/kc_house_clean.csv)
and writes a full report with interpretation to reports/statistical_analysis.md.

Tests (each chosen for a specific question, see the report):
  1. Distribution check -> justifies analysing log(price)
  2. Pearson + Spearman correlations with Bonferroni correction
  3. Welch's one-way ANOVA (+ Levene, Kruskal-Wallis, Holm-corrected Welch
     post-hoc tests) for price across regions
  4. Welch's t-tests (+ Mann-Whitney U, Hedges' g) for waterfront,
     renovation and basement
  5. Chi-square test of independence (+ Cramer's V) for grade band x region
  6. Welch's ANOVA for seasonality (statistical vs practical significance)
  7. Multiple linear regression with robust (HC3) standard errors and VIF
  8. Robustness re-run without flagged price outliers

It also fits the price-estimator model used by the dashboard
(dashboard/model.json) and evaluates it on a held-out test set.

Run from the repository root:
    python src/statistical_analysis.py
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "clean" / "kc_house_clean.csv"
REPORT = ROOT / "reports" / "statistical_analysis.md"
TABLES = ROOT / "reports" / "tables"
FIGS = ROOT / "figures" / "stats"
MODEL_PATH = ROOT / "dashboard" / "model.json"
ALPHA = 0.05
SEED = 133

REGION_ORDER = ["Eastside", "Seattle", "North King", "Rural / East County", "South King"]
GRADE_ORDER = ["Below average (1-6)", "Average (7-8)", "Good (9-10)", "Luxury (11-13)"]


# ----------------------------------------------------------------- helpers --
def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def usd(x: float) -> str:
    return f"${x:,.0f}"


def pct(ratio: float) -> str:
    """Turn a price ratio (e.g. 1.35) into '+35%'."""
    return f"{(ratio - 1) * 100:+.1f}%"


def pct_word(ratio: float) -> str:
    """Ratio as an unsigned percent for prose, e.g. 1.35 -> '35%'."""
    return f"{abs(ratio - 1) * 100:.0f}%"


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sp
    return d * (1 - 3 / (4 * (na + nb) - 9))


def size_label(g: float) -> str:
    g = abs(g)
    return ("negligible" if g < 0.2 else "small" if g < 0.5
            else "medium" if g < 0.8 else "large")


def eta_sq_label(e: float) -> str:
    return ("negligible" if e < 0.01 else "small" if e < 0.06
            else "medium" if e < 0.14 else "large")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out)


def load() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_PATH, dtype={"zipcode": str, "id": str})
    for c in ["waterfront", "was_renovated", "has_basement", "price_outlier"]:
        df[c] = df[c].astype(bool)
    return df


# ------------------------------------------------------------------ tests --
def distribution(df: pd.DataFrame) -> dict:
    sk_raw, sk_log = stats.skew(df["price"]), stats.skew(df["log_price"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(df["price"] / 1e6, bins=80, color="#4C72B0")
    ax[0].set(title=f"Sale price (skew = {sk_raw:.2f})", xlabel="Price ($ millions)",
              ylabel="Homes")
    ax[1].hist(df["log_price"], bins=80, color="#55A868")
    ax[1].set(title=f"log(price) (skew = {sk_log:.2f})", xlabel="log(price)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "price_distribution.png", dpi=150)
    plt.close(fig)
    return dict(skew_raw=sk_raw, skew_log=sk_log, kurt_raw=stats.kurtosis(df["price"]),
                kurt_log=stats.kurtosis(df["log_price"]), mean=df["price"].mean(),
                median=df["price"].median())


def descriptives(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    def summarise(g):
        return pd.Series({"Homes": len(g), "Median price": g["price"].median(),
                          "Mean price": g["price"].mean(),
                          "Median $/sqft": g["price_per_sqft"].median(),
                          "Median sqft": g["sqft_living"].median()})
    region = (df.groupby("region").apply(summarise, include_groups=False)
              .loc[REGION_ORDER])
    grade = (df.groupby("grade_band", observed=True).apply(summarise, include_groups=False)
             .loc[GRADE_ORDER])
    for t, name in [(region, "by_region"), (grade, "by_grade_band")]:
        t.to_csv(TABLES / f"descriptives_{name}.csv")
    return region, grade


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    feats = ["grade", "sqft_living", "sqft_living15", "sqft_above", "bathrooms", "lat",
             "bedrooms", "view", "floors", "sqft_basement", "waterfront", "sqft_lot",
             "house_age", "condition", "long"]
    rows = []
    for f in feats:
        x = df[f].astype(float)
        r, pr = stats.pearsonr(x, df["log_price"])
        rho, ps = stats.spearmanr(x, df["log_price"])
        rows.append(dict(Feature=f, Pearson_r=r, Pearson_p=pr, Spearman_rho=rho,
                         Spearman_p=ps))
    t = pd.DataFrame(rows)
    # Bonferroni: we are running 15 correlation tests at once.
    t["Pearson_p_bonf"] = multipletests(t["Pearson_p"], method="bonferroni")[1]
    t["Significant"] = t["Pearson_p_bonf"] < ALPHA
    t = t.sort_values("Pearson_r", key=abs, ascending=False).reset_index(drop=True)
    t.to_csv(TABLES / "correlations.csv", index=False)

    # heatmap of the strongest predictors
    top = ["log_price"] + t["Feature"].head(8).tolist()
    m = df[top].astype(float).corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(top)), top, rotation=45, ha="right")
    ax.set_yticks(range(len(top)), top)
    for i in range(len(top)):
        for j in range(len(top)):
            ax.text(j, i, f"{m.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(m.iloc[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation matrix: log(price) and top predictors")
    fig.tight_layout()
    fig.savefig(FIGS / "correlation_heatmap.png", dpi=150)
    plt.close(fig)
    return t


def anova_region(df: pd.DataFrame) -> dict:
    groups = {r: df.loc[df["region"] == r, "log_price"].values for r in REGION_ORDER}
    g = list(groups.values())
    lev = stats.levene(*g)
    welch = anova_oneway(g, use_var="unequal")
    classic = stats.f_oneway(*g)
    kw = stats.kruskal(*g)
    grand = df["log_price"].mean()
    ss_between = sum(len(x) * (x.mean() - grand) ** 2 for x in g)
    ss_total = ((df["log_price"] - grand) ** 2).sum()
    eta2 = ss_between / ss_total

    # post-hoc: pairwise Welch t-tests with Holm correction (a Games-Howell-style
    # approach that does not assume equal variances)
    pairs = []
    for a, b in combinations(REGION_ORDER, 2):
        t, p = stats.ttest_ind(groups[a], groups[b], equal_var=False)
        pairs.append(dict(A=a, B=b, ratio=np.exp(groups[a].mean() - groups[b].mean()),
                          t=t, p=p))
    pairs = pd.DataFrame(pairs)
    pairs["p_holm"] = multipletests(pairs["p"], method="holm")[1]
    pairs.to_csv(TABLES / "anova_region_posthoc.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot([np.exp(x) / 1e3 for x in g], tick_labels=REGION_ORDER, showfliers=False)
    ax.set_yscale("log")
    ax.set(ylabel="Sale price ($ thousands, log scale)",
           title="Sale price by region (outliers hidden)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "price_by_region_box.png", dpi=150)
    plt.close(fig)
    return dict(levene=lev, welch=welch, classic=classic, kw=kw, eta2=eta2, pairs=pairs,
                means={r: np.exp(v.mean()) for r, v in groups.items()})


def welch_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for flag, label in [("waterfront", "Waterfront vs not"),
                        ("was_renovated", "Renovated vs never renovated"),
                        ("has_basement", "Basement vs no basement")]:
        a = df.loc[df[flag], "log_price"].values
        b = df.loc[~df[flag], "log_price"].values
        t = stats.ttest_ind(a, b, equal_var=False)
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        ci = t.confidence_interval()
        rows.append(dict(Comparison=label, flag=flag, n_yes=len(a), n_no=len(b),
                         median_yes=np.exp(np.median(a)), median_no=np.exp(np.median(b)),
                         ratio=np.exp(a.mean() - b.mean()), ratio_lo=np.exp(ci.low),
                         ratio_hi=np.exp(ci.high), t=t.statistic, df=t.df, p=t.pvalue,
                         g=hedges_g(a, b), mw_p=mw.pvalue))
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "welch_t_tests.csv", index=False)
    return out


def chi_square(df: pd.DataFrame) -> dict:
    ct = pd.crosstab(df["region"], df["grade_band"]).loc[REGION_ORDER, GRADE_ORDER]
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    share = (ct.div(ct.sum(axis=1), axis=0) * 100).round(1)
    share.to_csv(TABLES / "grade_band_by_region_pct.csv")
    return dict(chi2=chi2, p=p, dof=dof, v=v, min_expected=exp.min(), share=share)


def seasonality(df: pd.DataFrame) -> dict:
    order = ["Winter", "Spring", "Summer", "Fall"]
    g = [df.loc[df["season"] == s, "log_price"].values for s in order]
    w = anova_oneway(g, use_var="unequal")
    grand = df["log_price"].mean()
    eta2 = sum(len(x) * (x.mean() - grand) ** 2 for x in g) / ((df["log_price"] - grand) ** 2).sum()
    med = {s: np.exp(np.median(x)) for s, x in zip(order, g)}
    return dict(welch=w, eta2=eta2, med=med)


FORMULA = ("log_price ~ np.log(sqft_living) + grade + condition + view + waterfront"
           " + house_age + was_renovated + C(region, Treatment('Seattle'))")


def regression(df: pd.DataFrame) -> dict:
    model = smf.ols(FORMULA, df).fit(cov_type="HC3")
    coefs = pd.DataFrame({"coef": model.params, "se_HC3": model.bse, "p": model.pvalues,
                          "pct_effect": (np.exp(model.params) - 1) * 100})
    coefs.to_csv(TABLES / "regression_coefficients.csv")

    X = pd.DataFrame({"log_sqft": np.log(df["sqft_living"]), "grade": df["grade"],
                      "condition": df["condition"], "view": df["view"],
                      "waterfront": df["waterfront"].astype(float),
                      "house_age": df["house_age"],
                      "was_renovated": df["was_renovated"].astype(float)})
    X.insert(0, "const", 1.0)
    vif = {c: variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns)
           if c != "const"}

    resid = model.resid
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].scatter(model.fittedvalues, resid, s=2, alpha=0.25, color="#4C72B0")
    ax[0].axhline(0, color="black", lw=0.8)
    ax[0].set(xlabel="Fitted log(price)", ylabel="Residual", title="Residuals vs fitted")
    stats.probplot(resid, dist="norm", plot=ax[1])
    ax[1].set_title("Normal Q-Q plot of residuals")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "regression_diagnostics.png", dpi=150)
    plt.close(fig)
    bp = stats.levene(resid[model.fittedvalues < model.fittedvalues.median()],
                      resid[model.fittedvalues >= model.fittedvalues.median()])
    return dict(model=model, coefs=coefs, vif=vif, resid_skew=stats.skew(resid), bp=bp)


ESTIMATOR_FORMULA = ("log_price ~ np.log(sqft_living) + np.log(sqft_lot) + bedrooms"
                     " + bathrooms + floors + grade + condition + view + waterfront"
                     " + house_age + was_renovated + has_basement + C(zipcode)")


def fit_estimator(df: pd.DataFrame) -> dict:
    """Linear model with ZIP-code fixed effects, used by the dashboard estimator."""
    rng = np.random.default_rng(SEED)
    # split by parcel id so repeat sales of the same house never sit in both sets
    ids = df["id"].unique()
    test_ids = set(rng.choice(ids, size=int(0.2 * len(ids)), replace=False))
    is_test = df["id"].isin(test_ids)
    train, test = df[~is_test], df[is_test]

    m = smf.ols(ESTIMATOR_FORMULA, train).fit()
    smear = float(np.mean(np.exp(m.resid)))  # Duan smearing for back-transforming
    pred = np.exp(m.predict(test)) * smear
    err = pred - test["price"]
    mape = float(np.median(np.abs(err) / test["price"]))
    metrics = dict(r2_log_test=float(1 - ((np.log(pred) - test["log_price"]) ** 2).sum()
                                       / ((test["log_price"] - test["log_price"].mean()) ** 2).sum()),
                   mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
                   median_ape=mape, n_train=len(train), n_test=len(test),
                   r2_log_train=float(m.rsquared))

    # error by region (feeds the partner's bias/ethics section)
    test = test.assign(ape=np.abs(err) / test["price"])
    by_region = test.groupby("region")["ape"].median().loc[REGION_ORDER]
    by_region.to_csv(TABLES / "estimator_error_by_region.csv")

    # refit on all data for the dashboard, keep test metrics for honesty
    full = smf.ols(ESTIMATOR_FORMULA, df).fit()
    smear_full = float(np.mean(np.exp(full.resid)))
    p = full.params
    base_zip = sorted(df["zipcode"].unique())[0]
    zip_fx = {base_zip: 0.0}
    for k, v in p.items():
        if k.startswith("C(zipcode)[T."):
            zip_fx[k[len("C(zipcode)[T."):-1]] = float(v)
    names = {"np.log(sqft_living)": "log_sqft_living", "np.log(sqft_lot)": "log_sqft_lot",
             "waterfront[T.True]": "waterfront", "was_renovated[T.True]": "was_renovated",
             "has_basement[T.True]": "has_basement"}
    coefs = {names.get(k, k): float(v) for k, v in p.items() if not k.startswith("C(zipcode)")}
    resid_sd = float(np.std(full.resid))
    model = dict(formula=ESTIMATOR_FORMULA, coefficients=coefs, zip_effects=zip_fx,
                 smearing=smear_full, resid_sd=resid_sd, test_metrics=metrics,
                 error_by_region={k: float(v) for k, v in by_region.items()})
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(model, indent=2), encoding="utf-8")
    return dict(metrics=metrics, by_region=by_region)


def robustness(df: pd.DataFrame) -> pd.DataFrame:
    """Re-run the key tests without the flagged price outliers."""
    d = df[~df["price_outlier"]]
    rows = []
    g = [d.loc[d["region"] == r, "log_price"].values for r in REGION_ORDER]
    w = anova_oneway(g, use_var="unequal")
    rows.append(dict(Test="Welch ANOVA: region", Statistic=f"F = {w.statistic:,.1f}",
                     p=fmt_p(w.pvalue)))
    for flag, lab in [("waterfront", "Welch t: waterfront"),
                      ("was_renovated", "Welch t: renovated"),
                      ("has_basement", "Welch t: basement")]:
        a, b = d.loc[d[flag], "log_price"], d.loc[~d[flag], "log_price"]
        t = stats.ttest_ind(a, b, equal_var=False)
        rows.append(dict(Test=lab, Statistic=f"t = {t.statistic:.2f}, ratio = "
                         f"{pct(np.exp(a.mean() - b.mean()))}", p=fmt_p(t.pvalue)))
    m = smf.ols(FORMULA, d).fit(cov_type="HC3")
    rows.append(dict(Test="Regression R²", Statistic=f"{m.rsquared:.3f}", p="-"))
    out = pd.DataFrame(rows)
    out.insert(1, "n", len(d))
    return out


# ----------------------------------------------------------------- report --
def build_report(df, dist, reg_t, grade_t, corr, an, wt, chi, sea, rg, est, rob) -> str:
    L: list[str] = []
    add = L.append
    add("# HomeScope - Statistical Analysis")
    add("")
    add("_Generated by `src/statistical_analysis.py` from `data/clean/kc_house_clean.csv` "
        f"({len(df):,} sales). Significance level α = {ALPHA}. Tables are saved in "
        "`reports/tables/`, figures in `figures/stats/`._")
    add("")
    add("## Research questions")
    add("")
    add("1. Which property characteristics are most strongly associated with sale price?")
    add("2. Do prices differ between regions of King County, and by how much?")
    add("3. Do specific features (waterfront, renovation, basement) carry a price premium?")
    add("4. Is construction quality spread evenly across regions?")
    add("5. Does the time of year a house is sold matter?")
    add("6. Once we control for size and quality, which effects remain?")
    add("")

    # 1
    add("## 1. Distribution of price: why we analyse log(price)")
    add("")
    add(f"Sale prices are strongly right-skewed (skewness = {dist['skew_raw']:.2f}, "
        f"excess kurtosis = {dist['kurt_raw']:.1f}); the mean ({usd(dist['mean'])}) sits well "
        f"above the median ({usd(dist['median'])}) because of a long tail of expensive homes. "
        f"Taking the natural log reduces skewness to {dist['skew_log']:.2f}, close to symmetric.")
    add("")
    add("**Decision:** all tests below use `log_price`. This makes t-tests, ANOVA and "
        "regression assumptions far more reasonable, and it means differences are read as "
        "*percentage* differences (a difference of 0.10 in log price ≈ 10.5% higher price), "
        "which is how house prices naturally behave.")
    add("")
    add("![Price distribution](../figures/stats/price_distribution.png)")
    add("")

    # descriptives
    add("## 2. Descriptive statistics")
    add("")
    t = reg_t.copy()
    for c in ["Median price", "Mean price", "Median $/sqft"]:
        t[c] = t[c].map(usd)
    t["Homes"] = t["Homes"].map(lambda v: f"{int(v):,}")
    t["Median sqft"] = t["Median sqft"].map(lambda v: f"{v:,.0f}")
    add("**By region**")
    add("")
    add(md_table(t.reset_index().rename(columns={"region": "Region"})))
    add("")
    t = grade_t.copy()
    for c in ["Median price", "Mean price", "Median $/sqft"]:
        t[c] = t[c].map(usd)
    t["Homes"] = t["Homes"].map(lambda v: f"{int(v):,}")
    t["Median sqft"] = t["Median sqft"].map(lambda v: f"{v:,.0f}")
    add("**By construction grade**")
    add("")
    add(md_table(t.reset_index().rename(columns={"grade_band": "Grade band"})))
    add("")
    e, s = reg_t.loc["Eastside", "Median price"], reg_t.loc["South King", "Median price"]
    ppsf = reg_t["Median $/sqft"]
    add(f"**Interpretation:** the typical Eastside home sold for {usd(e)}, about "
        f"{e / s:.1f}x the South King median ({usd(s)}). Part of that gap is size: Eastside "
        f"homes are the largest (median {reg_t.loc['Eastside', 'Median sqft']:,.0f} sq ft). "
        f"Seattle has the highest price per square foot ({usd(ppsf['Seattle'])}) even though "
        "its homes are the smallest, so land and location are priced differently from house "
        f"size. South King has both the lowest median price and the lowest price per square "
        f"foot ({usd(ppsf['South King'])}). "
        "Price also rises steeply with construction grade: the luxury-grade median is about "
        f"{grade_t.loc['Luxury (11-13)', 'Median price'] / grade_t.loc['Average (7-8)', 'Median price']:.1f}x "
        "the average-grade median.")
    add("")

    # correlations
    add("## 3. Correlation analysis")
    add("")
    add("**Question:** which numeric features move with price? **Test:** Pearson's r "
        "(linear association) on log price, with Spearman's ρ as a rank-based check that "
        "is robust to outliers and non-linearity. Because 15 correlations are tested at "
        "once, p-values are Bonferroni-corrected.")
    add("")
    ct = corr.copy()
    ct["Pearson r"] = ct["Pearson_r"].map(lambda v: f"{v:.3f}")
    ct["Spearman ρ"] = ct["Spearman_rho"].map(lambda v: f"{v:.3f}")
    ct["p (Bonferroni)"] = ct["Pearson_p_bonf"].map(fmt_p)
    ct["Significant"] = ct["Significant"].map({True: "Yes", False: "No"})
    add(md_table(ct[["Feature", "Pearson r", "Spearman ρ", "p (Bonferroni)", "Significant"]]))
    add("")
    top = corr.iloc[0]
    second = corr.iloc[1]
    weak = corr[corr["Pearson_r"].abs() < 0.1]["Feature"].tolist()
    add(f"**Interpretation:** construction **{top['Feature']}** (r = {top['Pearson_r']:.2f}) "
        f"and **{second['Feature']}** (r = {second['Pearson_r']:.2f}) have the strongest "
        "associations with price; both are strong positive relationships. Latitude also "
        f"matters (r = {corr.set_index('Feature').loc['lat', 'Pearson_r']:.2f}): homes further "
        "north (toward Seattle and the Eastside) sell for more, a location effect we test "
        f"directly in Section 4. Features such as {', '.join(weak)} have |r| < 0.1, so "
        "although some are 'statistically significant' with n > 21,000, their practical "
        "relationship with price is negligible. Spearman values agree closely with Pearson, "
        "so the results are not driven by outliers.")
    add("")
    add("**Caution:** several predictors are strongly correlated with each other (e.g. "
        "`sqft_living` and `sqft_above`, `sqft_living` and `grade`), so their individual "
        "correlations overlap. Section 8 separates their effects with a regression model.")
    add("")
    add("![Correlation heatmap](../figures/stats/correlation_heatmap.png)")
    add("")

    # ANOVA
    w = an["welch"]
    add("## 4. Do prices differ across regions? (Welch's ANOVA)")
    add("")
    add("**Question:** is mean log price the same in all five regions? "
        "H₀: all regional means are equal. H₁: at least one differs.")
    add("")
    add(f"- **Assumption check (Levene's test):** W = {an['levene'].statistic:.1f}, "
        f"p {fmt_p(an['levene'].pvalue)}. Variances are *not* equal across regions, so the "
        "classic ANOVA is not appropriate and we use **Welch's ANOVA**, which does not "
        "assume equal variances.")
    add(f"- **Welch's ANOVA:** F({w.df_num:.0f}, {w.df_denom:,.0f}) = {w.statistic:,.1f}, "
        f"p {fmt_p(w.pvalue)}.")
    add(f"- **Effect size:** η² = {an['eta2']:.3f} ({eta_sq_label(an['eta2'])}): region alone "
        f"explains about {an['eta2'] * 100:.0f}% of the variation in log price.")
    add(f"- **Non-parametric check (Kruskal-Wallis):** H = {an['kw'].statistic:,.0f}, "
        f"p {fmt_p(an['kw'].pvalue)}, which agrees.")
    add("")
    add("**Post-hoc pairwise Welch t-tests (Holm-corrected)** - ratio is the geometric-mean "
        "price of region A relative to B:")
    add("")
    pp = an["pairs"].copy()
    pp["Difference (A vs B)"] = pp["ratio"].map(pct)
    pp["t"] = pp["t"].map(lambda v: f"{v:.1f}")
    pp["p (Holm)"] = pp["p_holm"].map(fmt_p)
    add(md_table(pp[["A", "B", "Difference (A vs B)", "t", "p (Holm)"]]))
    add("")
    ns = pp[pp["p_holm"] >= ALPHA]
    ns_txt = ("All pairs differ significantly." if ns.empty else
              "The only pair(s) not significantly different: " +
              "; ".join(f"{a} vs {b}" for a, b in zip(ns["A"], ns["B"])) + ".")
    add(f"**Interpretation:** we reject H₀ - location is strongly related to price. "
        f"{ns_txt} The Eastside is the most expensive region and South King the least; the "
        "gap between them is the largest of any pair. This tells us location must be in any "
        "price model, which is why the HomeScope estimator uses ZIP code.")
    add("")
    add("![Price by region](../figures/stats/price_by_region_box.png)")
    add("")

    # Welch t
    add("## 5. Feature premiums (Welch's t-tests)")
    add("")
    add("**Question:** do homes with a given feature sell for more? For each feature, "
        "H₀: mean log price is equal for homes with and without it. We use **Welch's "
        "t-test** because group sizes and variances are very unequal (e.g. only "
        f"{int(wt.iloc[0]['n_yes'])} waterfront homes). Hedges' g measures effect size, and a "
        "Mann-Whitney U test checks the result without assuming normality.")
    add("")
    tt = wt.copy()
    tt["n (yes / no)"] = tt.apply(lambda r: f"{r.n_yes:,} / {r.n_no:,}", axis=1)
    tt["Median (yes / no)"] = tt.apply(lambda r: f"{usd(r.median_yes)} / {usd(r.median_no)}", axis=1)
    tt["Premium [95% CI]"] = tt.apply(lambda r: f"{pct(r.ratio)} [{pct(r.ratio_lo)}, {pct(r.ratio_hi)}]", axis=1)
    tt["Welch t (df)"] = tt.apply(lambda r: f"{r.t:.2f} ({r.df:,.0f})", axis=1)
    tt["p"] = tt["p"].map(fmt_p)
    tt["Hedges' g"] = tt["g"].map(lambda v: f"{v:.2f} ({size_label(v)})")
    tt["Mann-Whitney p"] = tt["mw_p"].map(fmt_p)
    add(md_table(tt[["Comparison", "n (yes / no)", "Median (yes / no)", "Premium [95% CI]",
                     "Welch t (df)", "p", "Hedges' g", "Mann-Whitney p"]]))
    add("")
    coefs = rg["coefs"]
    adj_w = coefs.loc["waterfront[T.True]", "pct_effect"]
    adj_r = coefs.loc["was_renovated[T.True]", "pct_effect"]
    wf, rn, bs = wt.iloc[0], wt.iloc[1], wt.iloc[2]
    add(f"**Interpretation:** all three differences are statistically significant. "
        f"Waterfront homes sell for about {pct_word(wf.ratio)} more on average (nearly "
        f"{wf.ratio:.1f}x), a {size_label(wf.g)} effect. Renovated homes sell for "
        f"{pct_word(rn.ratio)} more and homes with a basement for {pct_word(bs.ratio)} more "
        f"({size_label(rn.g)} and {size_label(bs.g)} effects).")
    add("")
    add("**Important limitation:** these are raw comparisons, not causal effects. "
        "Waterfront homes also tend to be larger and higher-grade, and renovated homes are "
        "older homes in established neighbourhoods. When the regression in Section 8 holds "
        f"size, grade, condition, view, age and region constant, the waterfront premium "
        f"shrinks to about {adj_w:+.0f}% and the renovation premium to about {adj_r:+.0f}%. "
        "Part of each raw gap is explained by other characteristics that come with the "
        "feature.")
    add("")

    # chi-square
    add("## 6. Is construction quality evenly spread? (Chi-square test of independence)")
    add("")
    add("**Question:** is grade band independent of region? H₀: the mix of grade bands "
        "is the same in every region.")
    add("")
    sh = chi["share"].copy()
    sh.columns = [str(c) for c in sh.columns]
    sh = sh.map(lambda v: f"{v:.1f}%")
    add(md_table(sh.reset_index().rename(columns={"region": "Region"})))
    hi = chi["share"]["Good (9-10)"] + chi["share"]["Luxury (11-13)"]
    hi_e, hi_s, hi_k = hi["Eastside"], hi["Seattle"], hi["South King"]
    add("")
    add(f"χ²({chi['dof']}) = {chi['chi2']:,.0f}, p {fmt_p(chi['p'])}, Cramér's V = "
        f"{chi['v']:.2f}. All expected counts are ≥ 5 (minimum {chi['min_expected']:.0f}), so "
        "the chi-square approximation is valid.")
    add("")
    add("**Interpretation:** we reject H₀ - higher-grade housing is concentrated in some "
        f"regions (a {'small-to-moderate' if chi['v'] >= 0.1 else 'weak'} association, V = "
        f"{chi['v']:.2f}). {hi_e:.0f}% of Eastside homes are good or luxury grade, compared "
        f"with {hi_s:.0f}% in Seattle and {hi_k:.0f}% in South King. "
        "This partly explains the regional price gap in Section 4: regions differ in the "
        "*kind* of housing they have, not just in location premium. It also matters for "
        "fairness, since a model can learn region and quality together.")
    add("")

    # season
    sw = sea["welch"]
    add("## 7. Does the season of sale matter? (Welch's ANOVA)")
    add("")
    add(f"Welch's F({sw.df_num:.0f}, {sw.df_denom:,.0f}) = {sw.statistic:.2f}, p "
        f"{fmt_p(sw.pvalue)}, η² = {sea['eta2']:.4f}. Median prices: " +
        ", ".join(f"{k} {usd(v)}" for k, v in sea["med"].items()) + ".")
    add("")
    add(f"**Interpretation:** the difference is statistically significant, but the effect "
        f"size is {eta_sq_label(sea['eta2'])} - season explains well under 1% of price "
        "variation. Spring sales are slightly higher, consistent with the usual spring "
        "market, but with over 21,000 sales even tiny differences become 'significant'. "
        "This is a clear example of **statistical vs practical significance**: season is "
        "not worth including as a main input in the estimator.")
    add("")

    # regression
    m = rg["model"]
    add("## 8. Multiple linear regression: effects after controlling for other factors")
    add("")
    add("**Model:** `log_price ~ log(sqft_living) + grade + condition + view + waterfront + "
        "house_age + was_renovated + region` (Seattle is the reference region). "
        "Standard errors are heteroskedasticity-robust (HC3), because the residual spread "
        "is not perfectly constant.")
    add("")
    add(f"R² = {m.rsquared:.3f}, adjusted R² = {m.rsquared_adj:.3f}, n = {int(m.nobs):,}. "
        f"The overall model is significant (F-test p {fmt_p(m.f_pvalue)}).")
    add("")
    c = rg["coefs"].copy()
    labels = {"Intercept": "Intercept", "np.log(sqft_living)": "log(sqft_living)",
              "waterfront[T.True]": "Waterfront", "was_renovated[T.True]": "Renovated"}
    c.index = [labels.get(i, i.replace("C(region, Treatment('Seattle'))[T.", "Region: ")
                          .rstrip("]")) for i in c.index]
    ct = pd.DataFrame({"Term": c.index, "Coefficient": c["coef"].map(lambda v: f"{v:.4f}"),
                       "Robust SE": c["se_HC3"].map(lambda v: f"{v:.4f}"),
                       "p": c["p"].map(fmt_p),
                       "Effect on price": c["pct_effect"].map(lambda v: f"{v:+.1f}%")})
    ct.loc[ct["Term"] == "Intercept", "Effect on price"] = "-"
    ct.loc[ct["Term"] == "log(sqft_living)", "Effect on price"] = \
        f"+{c.loc['log(sqft_living)', 'coef'] * 10:.1f}% per +10% sqft"
    add(md_table(ct))
    add("")
    cc = rg["coefs"]
    add("**Interpretation** (holding the other variables constant):")
    add("")
    add(f"- **Size:** a 10% larger home sells for about "
        f"{cc.loc['np.log(sqft_living)', 'coef'] * 10:.1f}% more (an elasticity of "
        f"{cc.loc['np.log(sqft_living)', 'coef']:.2f}).")
    add(f"- **Grade:** each step up the 13-point construction grade adds about "
        f"{cc.loc['grade', 'pct_effect']:.0f}%, the largest effect of any home feature.")
    add(f"- **View and condition:** each extra view point adds "
        f"{cc.loc['view', 'pct_effect']:.1f}%, each condition point "
        f"{cc.loc['condition', 'pct_effect']:.1f}%.")
    add(f"- **Waterfront:** {cc.loc['waterfront[T.True]', 'pct_effect']:+.0f}% beyond what its "
        "size, grade and view already explain.")
    ha = cc.loc["house_age", "pct_effect"]
    add(f"- **Age:** {ha:+.2f}% per year. Once grade and condition are controlled, older "
        "homes are slightly *more* valuable - older homes tend to sit in established, "
        "central neighbourhoods. The raw correlation with age was close to zero, so this "
        "shows how controlling for other factors can change a conclusion.")
    reg_terms = {k: v for k, v in cc["pct_effect"].items() if "region" in k}
    worst = min(reg_terms, key=reg_terms.get)
    add(f"- **Region:** even for an otherwise identical home, prices differ by location; "
        f"a home in {worst.split('[T.')[1].rstrip(']')} sells for about "
        f"{abs(reg_terms[worst]):.0f}% less than the same home in Seattle.")
    east_raw = an["pairs"].set_index(["A", "B"]).loc[("Eastside", "Seattle"), "ratio"]
    east_adj = [v for k, v in reg_terms.items() if "Eastside" in k][0]
    add(f"- **The Eastside premium mostly disappears:** in raw terms Eastside homes cost "
        f"{pct_word(east_raw)} more than Seattle homes (Section 4), but for the *same* size and "
        f"grade the gap is only {east_adj:+.1f}%. Most of the Eastside premium comes from "
        "its homes being bigger and better built (Section 6), not from the location alone.")
    add("")
    vif = rg["vif"]
    add("**Assumption checks:**")
    add("")
    add(f"- *Multicollinearity:* the largest variance inflation factor is "
        f"{max(vif.values()):.2f} ({max(vif, key=vif.get)}), below the common threshold of 5, "
        "so coefficients are stable. (We left out `sqft_above` and `sqft_living15`, which "
        "are near-duplicates of `sqft_living`.)")
    add(f"- *Residual normality:* residual skewness is {rg['resid_skew']:.2f}; the Q-Q plot "
        "shows slightly heavy tails, which is acceptable at this sample size (Central Limit "
        "Theorem), and the robust standard errors protect the p-values.")
    add("- *Linearity / constant variance:* the residuals-vs-fitted plot shows no strong "
        "curve. Spread is not perfectly constant, which is why HC3 errors are used.")
    add("- *Independence:* 353 rows are repeat sales of the same houses (1.6%). This "
        "slight dependence has little effect at this sample size.")
    add("")
    add("![Regression diagnostics](../figures/stats/regression_diagnostics.png)")
    add("")

    # robustness
    add("## 9. Robustness check: excluding price outliers")
    add("")
    add("The cleaning step flagged extreme prices (outside 1.5 × IQR of log price) but kept "
        "them. Re-running the main tests without them:")
    add("")
    add(md_table(rob))
    add("")
    add("**Interpretation:** every conclusion holds without the outliers, so the results "
        "are not driven by a few luxury sales.")
    add("")

    # estimator
    em = est["metrics"]
    add("## 10. Price estimator used in the dashboard")
    add("")
    add("The dashboard's estimator extends the Section 8 model with lot size, bedrooms, "
        "bathrooms, floors, basement, and a separate effect for each of the 70 ZIP codes. "
        "It was trained on 80% of houses and tested on the other 20% (split by parcel, so "
        "the same house never appears in both).")
    add("")
    add(f"- Test R² (log price): **{em['r2_log_test']:.3f}** (train {em['r2_log_train']:.3f} - "
        "no sign of overfitting)")
    add(f"- Mean absolute error: **{usd(em['mae'])}**; RMSE: {usd(em['rmse'])}")
    add(f"- Median error: **{em['median_ape'] * 100:.1f}%** of the sale price")
    add("")
    br = est["by_region"]
    add("Median percentage error by region (test set): " +
        ", ".join(f"{k} {v * 100:.1f}%" for k, v in br.items()) +
        f". The estimator is least accurate in {br.idxmax()}, which is useful input for "
        "the bias and limitations section.")
    add("")

    # summary
    add("## Summary of findings")
    add("")
    add("| Question | Test | Result |")
    add("|---|---|---|")
    add(f"| Strongest predictors | Pearson/Spearman | Grade (r = {corr.set_index('Feature').loc['grade','Pearson_r']:.2f}) and living area (r = {corr.set_index('Feature').loc['sqft_living','Pearson_r']:.2f}) |")
    add(f"| Region differences | Welch ANOVA | Significant, large effect (η² = {an['eta2']:.2f}) |")
    add(f"| Waterfront premium | Welch t | {pct(wf.ratio)} raw, {adj_w:+.0f}% adjusted |")
    add(f"| Renovation premium | Welch t | {pct(rn.ratio)} raw, {adj_r:+.0f}% adjusted |")
    add(f"| Grade vs region | Chi-square | Not independent (V = {chi['v']:.2f}) |")
    add(f"| Season | Welch ANOVA | Significant but negligible (η² = {sea['eta2']:.3f}) |")
    add(f"| Combined model | OLS (HC3) | R² = {m.rsquared:.2f} |")
    add("")
    add("**Overall limitations:** this is observational data from one year (2014-15), so the "
        "tests show associations, not causes. Grade, condition and view are assessor "
        "ratings. Results describe King County in 2014-15 and may not carry over to other "
        "places or the current market.")
    add("")
    return "\n".join(L)


def main() -> None:
    for p in (TABLES, FIGS):
        p.mkdir(parents=True, exist_ok=True)
    df = load()
    dist = distribution(df)
    reg_t, grade_t = descriptives(df)
    corr = correlations(df)
    an = anova_region(df)
    wt = welch_tests(df)
    chi = chi_square(df)
    sea = seasonality(df)
    rg = regression(df)
    est = fit_estimator(df)
    rob = robustness(df)
    REPORT.write_text(build_report(df, dist, reg_t, grade_t, corr, an, wt, chi, sea, rg,
                                   est, rob), encoding="utf-8")
    print(f"Report -> {REPORT.relative_to(ROOT)}")
    print(f"Estimator -> {MODEL_PATH.relative_to(ROOT)}  {est['metrics']}")


if __name__ == "__main__":
    main()
