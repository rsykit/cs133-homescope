"""
HomeScope - Interactive Dashboard
=================================

Explore King County house sales (2014-15), compare ZIP codes, and estimate the
sale price of a home.

Run from the repository root:
    streamlit run dashboard/app.py

Needs data/clean/kc_house_clean.csv and dashboard/model.json, which are created
by src/clean_data.py and src/statistical_analysis.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "clean" / "kc_house_clean.csv"
MODEL = ROOT / "dashboard" / "model.json"

REGION_ORDER = ["Eastside", "Seattle", "North King", "Rural / East County", "South King"]
GRADE_ORDER = ["Below average (1-6)", "Average (7-8)", "Good (9-10)", "Luxury (11-13)"]
# color-blind-safe palette (Okabe-Ito)
REGION_COLORS = dict(zip(REGION_ORDER, ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]))
SALE_YEAR = 2015  # the estimator values a home as if sold in 2014-15

st.set_page_config(page_title="HomeScope", page_icon="🏠", layout="wide")


# ------------------------------------------------------------------ data --
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, dtype={"zipcode": str, "id": str}, parse_dates=["date"])
    for c in ["waterfront", "was_renovated", "has_basement", "price_outlier"]:
        df[c] = df[c].astype(bool)
    df["zip_label"] = df["zipcode"] + " - " + df["city"]
    return df


@st.cache_data
def load_model() -> dict:
    return json.loads(MODEL.read_text())


def predict(model: dict, home: dict) -> float:
    """Predicted sale price (USD) from the ZIP fixed-effects regression."""
    c = model["coefficients"]
    x = (c["Intercept"]
         + c["log_sqft_living"] * np.log(home["sqft_living"])
         + c["log_sqft_lot"] * np.log(home["sqft_lot"])
         + c["bedrooms"] * home["bedrooms"] + c["bathrooms"] * home["bathrooms"]
         + c["floors"] * home["floors"] + c["grade"] * home["grade"]
         + c["condition"] * home["condition"] + c["view"] * home["view"]
         + c["waterfront"] * home["waterfront"] + c["house_age"] * home["house_age"]
         + c["was_renovated"] * home["was_renovated"]
         + c["has_basement"] * home["has_basement"]
         + model["zip_effects"][home["zipcode"]])
    return float(np.exp(x) * model["smearing"])


def money(x: float) -> str:
    return f"${x:,.0f}"


LOG_TICKS = [100_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000]


def price_axis(fig, log: bool) -> None:
    """Clean $ tick labels; on a log axis show only a few round values."""
    if log:
        fig.update_yaxes(tickvals=LOG_TICKS,
                         ticktext=[f"${v / 1e6:.0f}M" if v >= 1e6 else f"${v / 1e3:.0f}k"
                                   for v in LOG_TICKS])
    else:
        fig.update_yaxes(tickprefix="$", tickformat=",")


df_all = load_data()
model = load_model()
zip_labels = (df_all[["zipcode", "zip_label"]].drop_duplicates().sort_values("zipcode")
              .set_index("zipcode")["zip_label"].to_dict())

# --------------------------------------------------------------- sidebar --
st.sidebar.title("🏠 HomeScope")
st.sidebar.caption("King County, WA home sales · May 2014 - May 2015")
st.sidebar.header("Filter homes")
st.sidebar.caption("Filters apply to the Overview, Explore and Compare tabs.")

regions = st.sidebar.multiselect("Region", REGION_ORDER, default=REGION_ORDER)
zip_opts = sorted(df_all.loc[df_all["region"].isin(regions), "zipcode"].unique())
zips = st.sidebar.multiselect("ZIP code (optional)", zip_opts,
                              format_func=lambda z: zip_labels[z],
                              placeholder="All ZIP codes in the selected regions")
pmin, pmax = int(df_all["price"].min()), int(df_all["price"].max())
price_rng = st.sidebar.select_slider(
    "Price range",
    options=[75_000, 150_000, 250_000, 350_000, 450_000, 600_000, 800_000, 1_000_000,
             1_500_000, 2_000_000, 3_000_000, pmax],
    value=(75_000, pmax), format_func=lambda v: f"${v / 1e3:,.0f}k" if v < 1e6 else f"${v / 1e6:.1f}M")
beds = st.sidebar.slider("Bedrooms", 1, int(df_all["bedrooms"].max()), (1, 11))
sqft = st.sidebar.slider("Living area (sq ft)", 0, 14_000, (0, 14_000), step=250)
grades = st.sidebar.multiselect("Construction grade", GRADE_ORDER, default=GRADE_ORDER)
water_only = st.sidebar.checkbox("Waterfront only")
reno_only = st.sidebar.checkbox("Renovated only")

mask = (df_all["region"].isin(regions) & df_all["price"].between(*price_rng)
        & df_all["bedrooms"].between(*beds) & df_all["sqft_living"].between(*sqft)
        & df_all["grade_band"].isin(grades))
if zips:
    mask &= df_all["zipcode"].isin(zips)
if water_only:
    mask &= df_all["waterfront"]
if reno_only:
    mask &= df_all["was_renovated"]
df = df_all[mask]

st.sidebar.markdown(f"**{len(df):,}** of {len(df_all):,} homes match")
if st.sidebar.button("Reset filters"):
    st.session_state.clear()
    st.rerun()

# ------------------------------------------------------------------ main --
st.title("HomeScope: King County House Prices")
st.markdown("Explore what drives home prices in King County, Washington, compare "
            "neighborhoods, and estimate what a home would have sold for.")

tab_over, tab_explore, tab_est, tab_cmp, tab_about = st.tabs(
    ["📍 Overview", "📊 Explore", "💲 Price estimator", "⚖️ Compare ZIP codes",
     "ℹ️ About & limitations"])

# ---------------------------------------------------------- overview tab --
with tab_over:
    if df.empty:
        st.warning("No homes match these filters. Widen the filters in the sidebar.")
    else:
        k = st.columns(4)
        k[0].metric("Homes sold", f"{len(df):,}")
        k[1].metric("Median price", money(df["price"].median()),
                    delta=f"{df['price'].median() / df_all['price'].median() - 1:+.0%} vs county",
                    delta_color="off")
        k[2].metric("Median price / sq ft", money(df["price_per_sqft"].median()))
        k[3].metric("Median living area", f"{df['sqft_living'].median():,.0f} sq ft")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Where homes sold")
            color_by = st.radio("Color points by", ["Price", "Price per sq ft", "Region"],
                                horizontal=True)
            sample = df.sample(min(len(df), 8000), random_state=1)
            hover = dict(price=":$,.0f", sqft_living=":,", bedrooms=True, bathrooms=True,
                         grade=True, zip_label=True, lat=False, long=False)
            # Plot latitude/longitude directly so the dashboard still works without
            # internet access or external map tiles during the class presentation.
            if color_by == "Region":
                fig = px.scatter(sample, x="long", y="lat", color="region",
                                 color_discrete_map=REGION_COLORS,
                                 category_orders={"region": REGION_ORDER},
                                 hover_data=hover, height=520,
                                 labels={"long": "Longitude", "lat": "Latitude"})
            else:
                col = "price" if color_by == "Price" else "price_per_sqft"
                sample = sample.assign(_c=np.log10(sample[col]))
                ticks = ([2e5, 4e5, 7e5, 1e6, 2e6, 4e6] if col == "price"
                         else [100, 200, 300, 500, 800])
                fig = px.scatter(sample, x="long", y="lat", color="_c",
                                 color_continuous_scale="Viridis",
                                 hover_data=hover, height=520,
                                 labels={"long": "Longitude", "lat": "Latitude"})
                fig.update_coloraxes(colorbar=dict(
                    title=color_by, tickvals=np.log10(ticks),
                    ticktext=[f"${t / 1e6:.0f}M" if t >= 1e6 else f"${t / 1e3:.0f}k"
                              if t >= 1e3 else f"${t:.0f}" for t in ticks]))
            fig.update_traces(marker=dict(size=5, opacity=0.6))
            fig.update_xaxes(showgrid=False, zeroline=False)
            fig.update_yaxes(showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1)
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                              legend=dict(orientation="h", y=-0.08))
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
            if len(df) > 8000:
                st.caption(f"Showing a random 8,000 of {len(df):,} homes for speed.")

        with right:
            st.subheader("Median price by month")
            monthly = (df.groupby("sale_ym").agg(median=("price", "median"),
                                                 n=("price", "size")).reset_index())
            fig = px.line(monthly, x="sale_ym", y="median", markers=True,
                          labels={"sale_ym": "Month", "median": "Median price"},
                          hover_data={"n": True}, height=240)
            fig.update_yaxes(tickprefix="$", tickformat=",")
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")

            st.subheader("Most and least expensive ZIP codes")
            z = (df.groupby("zip_label").agg(median=("price", "median"), n=("price", "size"))
                 .query("n >= 10").sort_values("median"))
            if len(z) > 10:
                z = pd.concat([z.head(5), z.tail(5)])
            fig = px.bar(z.reset_index(), x="median", y="zip_label", orientation="h",
                         labels={"median": "Median price", "zip_label": ""},
                         hover_data={"n": True}, height=280,
                         color_discrete_sequence=["#0072B2"])
            fig.update_xaxes(tickprefix="$", tickformat=",")
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
            st.caption("ZIP codes with at least 10 sales in the current filter.")

# ----------------------------------------------------------- explore tab --
with tab_explore:
    if df.empty:
        st.warning("No homes match these filters.")
    else:
        st.subheader("How does price change with each feature?")
        feats = {"Living area (sq ft)": "sqft_living", "Construction grade": "grade",
                 "Bathrooms": "bathrooms", "Bedrooms": "bedrooms", "House age (years)": "house_age",
                 "View (0-4)": "view", "Condition (1-5)": "condition",
                 "Lot size (sq ft)": "sqft_lot", "Neighbours' living area": "sqft_living15"}
        c1, c2, c3 = st.columns(3)
        xlab = c1.selectbox("Feature", list(feats))
        clr = c2.selectbox("Color by", ["Region", "Grade band", "Waterfront", "None"])
        logy = c3.toggle("Log scale for price", value=True,
                         help="House prices are right-skewed; a log scale shows the pattern "
                              "more clearly.")
        xcol = feats[xlab]
        colmap = {"Region": "region", "Grade band": "grade_band", "Waterfront": "waterfront",
                  "None": None}
        s = df.sample(min(len(df), 6000), random_state=2)
        fig = px.scatter(s, x=xcol, y="price", color=colmap[clr], opacity=0.45,
                         log_y=logy, log_x=xcol == "sqft_lot",
                         color_discrete_map=REGION_COLORS if clr == "Region" else None,
                         category_orders={"region": REGION_ORDER, "grade_band": GRADE_ORDER},
                         labels={xcol: xlab, "price": "Sale price"},
                         hover_data={"zip_label": True, "sqft_living": ":,"}, height=460)
        price_axis(fig, logy)
        st.plotly_chart(fig, width="stretch")
        r = np.corrcoef(df[xcol], df["log_price"])[0, 1] if df[xcol].nunique() > 1 else np.nan
        st.caption(f"Correlation between {xlab.lower()} and log(price) for the filtered "
                   f"homes: r = {r:.2f}. See reports/statistical_analysis.md for the full tests.")

        a, b = st.columns(2)
        with a:
            st.subheader("Price by region")
            fig = px.box(df, x="region", y="price", color="region", points=False,
                         category_orders={"region": REGION_ORDER},
                         color_discrete_map=REGION_COLORS, log_y=True, height=380,
                         labels={"region": "", "price": "Sale price"})
            fig.update_layout(showlegend=False)
            price_axis(fig, True)
            st.plotly_chart(fig, width="stretch")
        with b:
            st.subheader("Feature premiums")
            rows = []
            for flag, lab in [("waterfront", "Waterfront"), ("was_renovated", "Renovated"),
                              ("has_basement", "Has basement")]:
                y, n = df.loc[df[flag], "price"], df.loc[~df[flag], "price"]
                if len(y) >= 5 and len(n) >= 5:
                    rows.append(dict(Feature=lab, With=y.median(), Without=n.median()))
            if rows:
                prem = pd.DataFrame(rows).melt("Feature", var_name="Group",
                                               value_name="Median price")
                fig = px.bar(prem, x="Feature", y="Median price", color="Group",
                             barmode="group", height=380, text_auto=".3s",
                             color_discrete_map={"With": "#009E73", "Without": "#999999"})
                fig.update_yaxes(tickprefix="$", tickformat=",")
                st.plotly_chart(fig, width="stretch")
                st.caption("Raw medians. They overlap with size and grade, so they are not "
                           "the effect of the feature alone.")
            else:
                st.info("Too few homes in one of the groups to compare.")

        st.subheader("ZIP code table")
        tbl = (df.groupby(["zipcode", "city", "region"])
               .agg(Homes=("price", "size"), Median_price=("price", "median"),
                    Median_ppsf=("price_per_sqft", "median"),
                    Median_sqft=("sqft_living", "median"), Median_grade=("grade", "median"))
               .reset_index().sort_values("Median_price", ascending=False))
        st.dataframe(tbl, hide_index=True, width="stretch", column_config={
            "zipcode": "ZIP", "city": "City", "region": "Region",
            "Median_price": st.column_config.NumberColumn("Median price", format="$%,d"),
            "Median_ppsf": st.column_config.NumberColumn("Median $/sq ft", format="$%d"),
            "Median_sqft": st.column_config.NumberColumn("Median sq ft", format="%,d"),
            "Median_grade": st.column_config.NumberColumn("Median grade", format="%.0f")})
        st.download_button("Download filtered homes (CSV)",
                           df.drop(columns=["zip_label"]).to_csv(index=False),
                           "homescope_filtered.csv", "text/csv")

# --------------------------------------------------------- estimator tab --
with tab_est:
    st.subheader("Estimate a home's sale price")
    st.caption("Enter a home's details. The estimate uses a regression model fitted to "
               "the 2014-15 sales, so it is in **2014-15 dollars**, not today's market. "
               "It ignores the sidebar filters.")
    tm = model["test_metrics"]
    i1, i2, i3 = st.columns(3)
    with i1:
        zip_e = st.selectbox("ZIP code", sorted(model["zip_effects"]),
                             index=sorted(model["zip_effects"]).index("98103"),
                             format_func=lambda z: zip_labels.get(z, z))
        sqft_e = st.number_input("Living area (sq ft)", 400, 10_000, 2_000, step=50)
        lot_e = st.number_input("Lot size (sq ft)", 600, 500_000, 6_000, step=100)
        basement_e = st.checkbox("Has a basement")
    with i2:
        bed_e = st.slider("Bedrooms", 1, 8, 3)
        bath_e = st.slider("Bathrooms", 0.75, 6.0, 2.0, step=0.25)
        floors_e = st.select_slider("Floors", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], 1.0)
        built_e = st.number_input("Year built", 1900, 2015, 1975)
    with i3:
        grade_e = st.slider("Construction grade (7 = average)", 3, 13, 7,
                            help="King County's 1-13 building grade: 7 is average "
                                 "construction, 11+ is custom/luxury.")
        cond_e = st.slider("Condition (3 = average)", 1, 5, 3)
        view_e = st.slider("View quality (0 = none)", 0, 4, 0)
        water_e = st.checkbox("Waterfront")
        reno_e = st.checkbox("Renovated")

    home = dict(zipcode=zip_e, sqft_living=sqft_e, sqft_lot=lot_e, bedrooms=bed_e,
                bathrooms=bath_e, floors=floors_e, grade=grade_e, condition=cond_e,
                view=view_e, waterfront=int(water_e), house_age=max(SALE_YEAR - built_e, 0),
                was_renovated=int(reno_e), has_basement=int(basement_e))
    est = predict(model, home)
    # 80% prediction interval from the residual spread on the log scale
    z80 = 1.2816
    lo, hi = est * np.exp(-z80 * model["resid_sd"]), est * np.exp(z80 * model["resid_sd"])

    zip_df = df_all[df_all["zipcode"] == zip_e]
    r1, r2, r3 = st.columns(3)
    r1.metric("Estimated sale price", money(est))
    r2.metric("Likely range (80%)", f"{money(lo)} - {money(hi)}")
    r3.metric(f"ZIP {zip_e} median", money(zip_df["price"].median()),
              delta=f"Estimate is {est / zip_df['price'].median() - 1:+.0%}", delta_color="off")

    # warn when the inputs are unusual for that ZIP (extrapolation)
    warn = []
    if not zip_df["sqft_living"].quantile(0.01) <= sqft_e <= zip_df["sqft_living"].quantile(0.99):
        warn.append("living area")
    if not zip_df["grade"].min() <= grade_e <= zip_df["grade"].max():
        warn.append("grade")
    if water_e and not zip_df["waterfront"].any():
        warn.append("waterfront (no waterfront sales in this ZIP)")
    if warn:
        st.warning("This home is unusual for ZIP " + zip_e + " (" + ", ".join(warn) +
                   "), so the estimate is less reliable.")

    a, b = st.columns([3, 2])
    with a:
        st.markdown("**The same home in other ZIP codes**")
        other = pd.DataFrame([dict(zipcode=z, label=zip_labels.get(z, z),
                                   estimate=predict(model, {**home, "zipcode": z}))
                              for z in model["zip_effects"]])
        other["region"] = other["zipcode"].map(
            df_all.drop_duplicates("zipcode").set_index("zipcode")["region"])
        other = other.sort_values("estimate")
        other["selected"] = np.where(other["zipcode"] == zip_e, "Selected ZIP", other["region"])
        cmap = {**REGION_COLORS, "Selected ZIP": "#000000"}
        fig = px.bar(other, x="label", y="estimate", color="selected",
                     color_discrete_map=cmap, height=380,
                     labels={"label": "", "estimate": "Estimated price", "selected": ""},
                     category_orders={"selected": ["Selected ZIP"] + REGION_ORDER})
        # keep bars sorted by price even though each color is its own trace
        fig.update_xaxes(showticklabels=False, categoryorder="array",
                         categoryarray=other["label"].tolist())
        fig.update_yaxes(tickprefix="$", tickformat=",")
        fig.update_layout(legend=dict(orientation="h", y=1.15), margin=dict(t=40), bargap=0.1)
        st.plotly_chart(fig, width="stretch")
        cheapest, dearest = other.iloc[0], other.iloc[-1]
        st.caption(f"Hover for each ZIP. Cheapest: {cheapest['label']} "
                   f"({money(cheapest['estimate'])}); most expensive: {dearest['label']} "
                   f"({money(dearest['estimate'])}).")
    with b:
        st.markdown("**What moves the estimate?**")
        base = predict(model, home)
        tweaks = {
            "+250 sq ft": {**home, "sqft_living": sqft_e + 250},
            "+1 grade": {**home, "grade": min(grade_e + 1, 13)},
            "+1 bathroom": {**home, "bathrooms": bath_e + 1},
            "+1 condition": {**home, "condition": min(cond_e + 1, 5)},
            "+1 view": {**home, "view": min(view_e + 1, 4)},
            "Renovated": {**home, "was_renovated": 1},
        }
        eff = pd.DataFrame([dict(Change=k, Effect=predict(model, v) - base)
                            for k, v in tweaks.items()]).sort_values("Effect")
        fig = px.bar(eff, x="Effect", y="Change", orientation="h", height=380,
                     text=eff["Effect"].map(lambda v: f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"),
                     color_discrete_sequence=["#009E73"], labels={"Change": ""})
        fig.update_xaxes(tickprefix="$", tickformat=",", title="Change in estimate")
        st.plotly_chart(fig, width="stretch")

    st.markdown(f"**Similar recent sales in ZIP {zip_e}**")
    comp = zip_df.assign(
        similarity=(np.abs(np.log(zip_df["sqft_living"] / sqft_e)) * 3
                    + np.abs(zip_df["grade"] - grade_e) * 0.5
                    + np.abs(zip_df["bedrooms"] - bed_e) * 0.3)).nsmallest(8, "similarity")
    st.dataframe(comp[["date", "price", "sqft_living", "bedrooms", "bathrooms", "grade",
                       "yr_built", "condition"]],
                 hide_index=True, width="stretch", column_config={
                     "date": st.column_config.DateColumn("Sold", format="MMM YYYY"),
                     "price": st.column_config.NumberColumn("Price", format="$%,d"),
                     "sqft_living": st.column_config.NumberColumn("Sq ft", format="%,d"),
                     "yr_built": st.column_config.NumberColumn("Built", format="%d")})
    st.info(f"On held-out test homes the model's typical error was "
            f"{tm['median_ape'] * 100:.0f}% of the sale price (R² = {tm['r2_log_test']:.2f} "
            "on log price). Treat the estimate as a starting point, not an appraisal.")

# ----------------------------------------------------------- compare tab --
with tab_cmp:
    st.subheader("Compare ZIP codes side by side")
    default = [z for z in ["98103", "98004", "98042"] if z in zip_labels]
    pick = st.multiselect("Choose 2-4 ZIP codes", list(zip_labels), default=default,
                          max_selections=4, format_func=lambda z: zip_labels[z])
    st.caption("Uses the sidebar filters (except the ZIP and region filters).")
    if len(pick) < 2:
        st.info("Pick at least two ZIP codes.")
    else:
        cmask = (df_all["price"].between(*price_rng) & df_all["bedrooms"].between(*beds)
                 & df_all["sqft_living"].between(*sqft) & df_all["grade_band"].isin(grades)
                 & df_all["zipcode"].isin(pick))
        if water_only:
            cmask &= df_all["waterfront"]
        if reno_only:
            cmask &= df_all["was_renovated"]
        cdf = df_all[cmask]
        cols = st.columns(len(pick))
        for col, z in zip(cols, pick):
            d = cdf[cdf["zipcode"] == z]
            col.markdown(f"#### {zip_labels[z]}")
            if d.empty:
                col.write("No matching homes.")
                continue
            col.metric("Homes", f"{len(d):,}")
            col.metric("Median price", money(d["price"].median()))
            col.metric("Median $/sq ft", money(d["price_per_sqft"].median()))
            col.metric("Median size", f"{d['sqft_living'].median():,.0f} sq ft")
            col.metric("Median year built", f"{d['yr_built'].median():.0f}")
            col.metric("Good/luxury grade", f"{(d['grade'] >= 9).mean():.0%}")
        fig = px.histogram(cdf, x="price", color="zip_label", barmode="overlay",
                           histnorm="percent", nbins=60, opacity=0.55, log_x=False,
                           labels={"price": "Sale price", "zip_label": "ZIP"}, height=380)
        fig.update_xaxes(tickprefix="$", tickformat=",")
        fig.update_yaxes(title="% of homes in ZIP")
        st.plotly_chart(fig, width="stretch")
        fig = px.box(cdf, x="zip_label", y="price_per_sqft", color="zip_label",
                     labels={"zip_label": "", "price_per_sqft": "Price per sq ft"}, height=340)
        fig.update_layout(showlegend=False)
        fig.update_yaxes(tickprefix="$")
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------- about tab --
with tab_about:
    st.subheader("About the data")
    st.markdown(f"""
- **Source:** King County House Sales, May 2014 - May 2015 (Kaggle, *harlfoxem/housesalesprediction*).
- **Cleaning:** {21_613:,} raw sales → {len(df_all):,} after removing homes with 0 bedrooms or
  bathrooms and one impossible 33-bedroom record. Renovation years of 0 were recoded as
  "never renovated" and extreme prices were flagged but kept. Full log:
  `reports/data_cleaning_report.md`.
- **Statistics:** correlations, Welch's ANOVA, Welch's t-tests, chi-square and a robust
  regression - see `reports/statistical_analysis.md`.
""")
    st.subheader("How the estimator works")
    st.markdown(f"""
A linear regression on **log(price)** using living area, lot size, bedrooms, bathrooms,
floors, grade, condition, view, waterfront, age, renovation, basement and a separate
adjustment for each ZIP code. It was tested on 20% of homes it had never seen:

| Metric | Value |
|---|---|
| R² (log price) | {tm['r2_log_test']:.3f} |
| Median % error | {tm['median_ape'] * 100:.1f}% |
| Mean absolute error | {money(tm['mae'])} |
""")
    err = pd.Series(model["error_by_region"]).mul(100).reindex(REGION_ORDER)
    fig = px.bar(err.reset_index(), x="index", y=0, height=300,
                 labels={"index": "", "0": "Median % error"},
                 color="index", color_discrete_map=REGION_COLORS)
    fig.update_layout(showlegend=False, yaxis_title="Median % error (test set)")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Limitations")
    st.markdown("""
- Prices are from **2014-15** and are not adjusted to today's market.
- The estimate reflects historical patterns. It is **not a professional appraisal** and
  cannot see interior finishes, recent upgrades or market conditions.
- Location effects can carry historical inequality (for example past lending and zoning
  practices). Showing the same home's price across ZIP codes makes that visible, but the
  model does not explain *why* the gaps exist.
- Grade, condition and view are assessor ratings and can be subjective.
""")
    st.subheader("Bias & ethics findings")
    st.markdown("""
- **Only King County, only May 2014 - May 2015.** The patterns describe one market in one
  year. The model also has no sale-date term, so it ignores price changes within that year.
- **Location matters a lot.** With every other feature the same, the ZIP adjustment alone
  changes the estimate by about **3.9x** between the lowest (98023 Federal Way) and
  highest (98039 Medina) ZIP. ZIP code also reflects income, wealth and the history of
  segregation, so it can act as a proxy for things the model never uses directly.
- **Errors are not even.** Seattle has the largest errors (12.5% median error; 28% of homes
  off by more than 20%), and some single ZIPs such as 98118 are off by over 20% for a
  typical home.
- **Cheap homes are over-estimated and expensive homes under-estimated.** In property-tax
  assessment, this pattern is called *regressive*: owners of cheaper homes are valued too high.
- **Use it as an educational estimate only**, not for lending, insurance, tax or sale decisions.

Full discussion: `reports/bias_ethics.md`.
""")
    band_path = ROOT / "reports" / "tables" / "estimator_bias_by_price_band.csv"
    if band_path.exists():
        band = pd.read_csv(band_path)
        st.markdown("**Estimator error by actual sale price (held-out test homes)**")
        st.dataframe(pd.DataFrame({
            "Sale price group": band["price_band"],
            "Test homes": band["n"],
            "Median % error": band["median_ape"].map("{:.1%}".format),
            "Typical direction": band["median_signed"].map(
                lambda s: f"over-estimates by {s:.1%}" if s > 0 else f"under-estimates by {-s:.1%}"),
            "Off by > 20%": band["share_over_20"].map("{:.0%}".format),
        }), hide_index=True, width="stretch")
