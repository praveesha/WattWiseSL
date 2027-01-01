"""WattWise SL: Streamlit interface. Presentation only; all logic lives in src/."""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.explain import MONTH_NAMES
from src.predict import InputError, Forecast, MAX_KWH, load_json, load_model, predict_next_month

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
PRIMARY = "#1f6f8b"
ACCENT = "#e07a1f"
DISCLAIMER = (
    "This is a statistical estimate of household electricity **consumption in kWh**. "
    "It is **not** an official electricity bill and does not predict tariffs."
)
PAGES = ["Home", "Forecast", "Consumption History", "Model Insights", "About the Dataset", "About the Model"]

st.set_page_config(page_title="WattWise SL", page_icon="⚡", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1150px;}
    div[data-testid="stMetric"] {background: rgba(128,128,128,0.08); border: 1px solid rgba(128,128,128,0.25); border-radius: 10px; padding: 14px 18px;}
    h1, h2, h3 {letter-spacing: -0.01em;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model…")
def get_model():
    return load_model()


@st.cache_data
def get_report(name: str) -> dict | None:
    return load_json(ROOT / name)


def month_labels(last_month: int, n: int) -> list[str]:
    """Calendar-month names for n consecutive months ending at last_month (1-12)."""
    return [MONTH_NAMES[(last_month - 1 - (n - 1 - i)) % 12][:3] for i in range(n)]


def caption_missing(what: str) -> None:
    st.info(f"{what} is not available in this deployment.")


# ---------------------------------------------------------------- pages
def page_home() -> None:
    st.title("⚡ WattWise SL")
    st.subheader("Explainable household electricity forecasting for Sri Lanka")
    st.write(
        "Enter your last three monthly electricity readings and get an estimate of next month's "
        "consumption, together with a plain-language explanation of what drove the estimate."
    )
    inspection, evaluation = get_report("reports/data_inspection.json"), get_report("reports/evaluation.json")
    c1, c2, c3 = st.columns(3)
    if inspection:
        c1.metric("Households in training data", f"{inspection['coverage']['households']:,}")
        c2.metric("Months of data", inspection["coverage"]["months"])
    if evaluation:
        mae = evaluation["overall"]["CatBoost (tuned)"]["MAE"]
        c3.metric("Average test error", f"{mae:.0f} kWh", help="Mean absolute error on unseen Aug–Oct 2024 data.")
    st.divider()
    st.markdown(
        "**How it works**\n"
        "1. Go to **Forecast** and enter consumption for the last three months.\n"
        "2. The model (CatBoost, trained on real LIRNEasia data) predicts next month's kWh.\n"
        "3. An exact SHAP explanation shows how each input moved the estimate."
    )
    st.info(DISCLAIMER)
    st.caption(
        "Trained on non-smart-meter households in LECO service areas; not representative of all Sri Lankan households."
    )


def forecast_charts(fc: Forecast, values: list[float], last_month: int) -> None:
    labels = month_labels(last_month, 3) + [MONTH_NAMES[fc.target_month - 1][:3]]
    df = pd.DataFrame(
        {
            "Month": labels,
            "order": range(4),
            "kWh": values[-3:] + [fc.forecast_kwh],
            "Type": ["Your reading"] * 3 + ["Forecast"],
        }
    )
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Month:N", sort=alt.SortField("order"), title=None),
            y=alt.Y("kWh:Q", title="kWh"),
            color=alt.Color("Type:N", scale=alt.Scale(domain=["Your reading", "Forecast"], range=[PRIMARY, ACCENT]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["Month", alt.Tooltip("kWh:Q", format=".0f"), "Type"],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, width="stretch")


def effects_chart(fc: Forecast) -> None:
    df = pd.DataFrame(fc.explanation["effects"])
    df["label"] = df["factor"] + " (" + df["value"] + ")"
    df["Direction"] = df["effect_kwh"].map(lambda x: "Raises forecast" if x >= 0 else "Lowers forecast")
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("label:N", sort=None, title=None),
            x=alt.X("effect_kwh:Q", title="Effect on forecast (kWh)"),
            color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises forecast", "Lowers forecast"], range=["#c0392b", "#2471a3"]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["label", alt.Tooltip("effect_kwh:Q", format=".1f")],
        )
        .properties(height=240)
    )
    st.altair_chart(chart, width="stretch")


def page_forecast() -> None:
    st.title("Electricity Consumption Forecast")
    st.write("Enter your recent monthly consumption in kWh (units), as printed on your electricity bill.")
    with st.form("forecast_form"):
        last_month = st.selectbox("Month of your most recent reading", range(1, 13), index=8, format_func=lambda m: MONTH_NAMES[m - 1])
        cols = st.columns(3)
        labels = month_labels(last_month, 3)
        inputs = [
            cols[i].number_input(
                f"{labels[i]}: {['3 months ago', '2 months ago', 'most recent month'][i]} (kWh)",
                min_value=0.0, max_value=MAX_KWH, value=None, step=1.0, placeholder="e.g. 120",
            )
            for i in range(3)
        ]
        submitted = st.form_submit_button("Forecast next month", type="primary")
    if not submitted:
        st.caption(DISCLAIMER)
        return
    try:
        fc = predict_next_month(get_model(), list(inputs), last_month)
    except InputError as exc:
        st.error(str(exc))
        return
    for w in fc.warnings:
        st.warning(w)

    evaluation = get_report("reports/evaluation.json")
    mae = evaluation["overall"]["CatBoost (tuned)"]["MAE"] if evaluation else None
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Forecast for {MONTH_NAMES[fc.target_month - 1]}", f"{fc.forecast_kwh:,.0f} kWh")
    pct = f"{fc.change_pct:+.1f}%" if fc.change_pct is not None else None
    c2.metric("Change vs most recent month", f"{fc.change_kwh:+,.0f} kWh", delta=pct, delta_color="off")
    if mae is not None:
        c3.metric("Average error (held-out data)", f"{mae:.0f} kWh", help="Average absolute error on unseen months; larger for high-consumption homes.")

    left, right = st.columns(2)
    with left:
        st.subheader("Trend")
        forecast_charts(fc, [float(v) for v in inputs], last_month)
    with right:
        st.subheader("Why this forecast?")
        effects_chart(fc)
    st.markdown(fc.explanation["text"].replace("\n", "\n\n"))
    st.info(DISCLAIMER)


def page_history() -> None:
    st.title("Consumption History")
    st.write("Look at your own recent usage, and see how it compares with the wider trend in the dataset.")
    st.subheader("Your usage")
    raw = st.text_input("Monthly consumption in kWh, oldest first, separated by commas (up to 12 months)", placeholder="110, 125, 98, 140, 132, 121")
    last_month = st.selectbox("Month of the last value", range(1, 13), index=8, format_func=lambda m: MONTH_NAMES[m - 1], key="hist_month")
    if raw.strip():
        try:
            vals = [float(x) for x in raw.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            st.error("Please enter numbers separated by commas.")
            vals = []
        if vals and (len(vals) > 12 or any(v < 0 or v > MAX_KWH for v in vals)):
            st.error(f"Enter 1–12 values between 0 and {MAX_KWH:,.0f} kWh.")
        elif vals:
            df = pd.DataFrame({"Month": month_labels(last_month, len(vals)), "order": range(len(vals)), "kWh": vals})
            chart = (
                alt.Chart(df).mark_line(point=True, color=PRIMARY)
                .encode(x=alt.X("Month:N", sort=alt.SortField("order"), title=None), y=alt.Y("kWh:Q", scale=alt.Scale(zero=True)), tooltip=["Month", "kWh"])
                .properties(height=280)
            )
            st.altair_chart(chart, width="stretch")
            a, b, c = st.columns(3)
            a.metric("Average", f"{sum(vals) / len(vals):,.0f} kWh")
            b.metric("Highest", f"{max(vals):,.0f} kWh")
            if len(vals) > 1:
                prev = vals[-2]
                c.metric("Latest vs previous month", f"{vals[-1]:,.0f} kWh", delta=f"{vals[-1] - prev:+,.0f} kWh", delta_color="off")
    st.subheader("Dataset-wide trend")
    inspection = get_report("reports/data_inspection.json")
    if not inspection:
        caption_missing("Dataset summary")
        return
    ms = pd.DataFrame(inspection["monthly_summary"]).T.reset_index(names="month")
    ms["month"] = pd.to_datetime(ms["month"])
    long = ms.melt(id_vars="month", value_vars=["median", "mean"], var_name="Statistic", value_name="kWh")
    chart = (
        alt.Chart(long).mark_line(point=True)
        .encode(x=alt.X("month:T", title=None), y=alt.Y("kWh:Q", title="kWh per household"), color=alt.Color("Statistic:N", legend=alt.Legend(orient="top", title=None)), tooltip=["month:T", alt.Tooltip("kWh:Q", format=".1f"), "Statistic"])
        .properties(height=280)
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Aggregate over all households in the LIRNEasia non-smart-meter data (LECO areas). No individual household is shown.")


def page_insights() -> None:
    st.title("Model Insights")
    ev = get_report("reports/evaluation.json")
    if not ev:
        caption_missing("Evaluation report")
        return
    st.subheader("Model comparison (held-out Aug–Oct 2024)")
    table = pd.DataFrame(ev["overall"]).T[["MAE", "RMSE", "R2"]].rename(columns={"MAE": "MAE (kWh)", "RMSE": "RMSE (kWh)", "R2": "R²"})
    st.dataframe(table.style.format({"MAE (kWh)": "{:.2f}", "RMSE (kWh)": "{:.2f}", "R²": "{:.3f}"}), width="stretch")
    boot = ev["paired_bootstrap_mae_diff_CatBoost_minus_other"]
    dt, pers = boot["DecisionTree (baseline)"]["ci95"], boot["Persistence (last month)"]["ci95"]
    st.markdown(
        f"- CatBoost beats the DecisionTree baseline on MAE (difference 95% CI {dt[0]:+.2f} to {dt[1]:+.2f} kWh).\n"
        f"- Against simply repeating last month's value, CatBoost's MAE difference is {pers[0]:+.2f} to {pers[1]:+.2f} kWh: "
        "**not statistically distinguishable**. Month-to-month consumption is highly autocorrelated, so simple forecasts are strong.\n"
        "- The test window is three months and does not cover a full seasonal cycle."
    )
    a, b = st.columns(2)
    for col, name, cap in (
        (a, "actual_vs_predicted.png", "Actual vs predicted"),
        (b, "residual_analysis.png", "Residual analysis"),
    ):
        if (FIGURES / name).exists():
            col.image(str(FIGURES / name), caption=cap)
    st.subheader("What the model relies on (SHAP)")
    shap = get_report("reports/shap_summary.json")
    if shap:
        imp = pd.Series(shap["mean_abs_shap_kwh_by_factor"], name="Mean |effect| (kWh)")
        st.bar_chart(imp, horizontal=True, color=PRIMARY)
    if (FIGURES / "shap_summary.png").exists():
        st.image(str(FIGURES / "shap_summary.png"), caption="SHAP summary on test rows: colour = feature value, x = effect on the forecast")
    st.caption(
        "Explanations describe how the model uses its inputs. They are not evidence that an input causes consumption, "
        "and correlated inputs (last month, 3-month average) share credit."
    )


def page_dataset() -> None:
    st.title("About the Dataset")
    st.markdown(
        "**Source:** LIRNEasia, *Sri Lankan Residential Electricity Consumption* (non-smart-meter monthly data), licence CC BY 4.0. "
        "[Zenodo](https://zenodo.org/records/15023048) · [GitHub](https://github.com/LIRNEasia/SL_electricity_consumption) · "
        "[Kaggle](https://www.kaggle.com/datasets/lirneasia/sri-lankan-residential-electricity-consumption)"
    )
    ins = get_report("reports/data_inspection.json")
    if ins:
        c = ins["coverage"]
        a, b, d = st.columns(3)
        a.metric("Households", f"{c['households']:,}")
        b.metric("Months", c["months"], help=f"{ins['month_format']['min']} to {ins['month_format']['max']}")
        d.metric("Rows", f"{ins['rows']:,}")
        st.markdown(
            f"- Blank consumption values: {ins['consumption_parsing']['blank_values']:,} (never imputed).\n"
            f"- Zero-consumption readings: {ins['consumption_stats']['zero']:,} (kept; may indicate vacancy).\n"
            f"- Duplicates: {ins['duplicates']['duplicate_household_month']}."
        )
    st.warning(
        "Coverage is limited to LECO service areas and is **not nationally representative**. "
        "Consumption is assumed to be monthly kWh; the source documentation labels it inconsistently."
    )


def page_model() -> None:
    st.title("About the Model")
    params = get_report("models/best_params.json")
    st.markdown(
        "**Task:** supervised regression. Predict next month's household consumption (kWh).\n\n"
        "**Inputs:** the last three monthly readings, their mean and standard deviation, and a cyclical encoding of the target month. "
        "Only past values are used.\n\n"
        "**Models:** a DecisionTree baseline and a CatBoost regressor tuned with Optuna on a chronological validation window "
        "(no random train/test split). The CatBoost model is explained with exact TreeSHAP values.\n\n"
        "**Limitations:** the model is about as accurate as repeating last month's value; it under-predicts for very high-consumption "
        "households; it was trained on about two years (25 months) of LECO-area data; and it says nothing about *why* your household uses energy."
    )
    if params:
        cb = params["catboost"]
        st.subheader("Selected CatBoost hyperparameters")
        st.table(pd.DataFrame({"value": {k: cb[k] for k in ("depth", "learning_rate", "l2_leaf_reg", "loss_function", "iterations")}}).astype(str))
    st.info(DISCLAIMER)


PAGE_FUNCS = {
    "Home": page_home,
    "Forecast": page_forecast,
    "Consumption History": page_history,
    "Model Insights": page_insights,
    "About the Dataset": page_dataset,
    "About the Model": page_model,
}

with st.sidebar:
    st.markdown("## ⚡ WattWise SL")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.caption("Forecasts are estimates, not electricity bills.")
PAGE_FUNCS[page]()
