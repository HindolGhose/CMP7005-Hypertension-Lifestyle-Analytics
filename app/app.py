# app.py - Lifestyle Risk Explorer (Streamlit)
# run: streamlit run app/app.py

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    LIFESTYLE_ORDERS,
    cluster_profile,
    prevalence_by,
    preprocess_lifestyle,
)


st.set_page_config(page_title="Lifestyle Risk Explorer",
                   page_icon="🩺",
                   layout="wide")


@st.cache_data
def load_data(path):
    return preprocess_lifestyle(pd.read_csv(path))


DATA_PATH = os.environ.get(
    "HTN_DATA_PATH",
    os.path.join(os.path.dirname(__file__), "..", "data", "hypertension_dataset_5000.csv"),
)
df = load_data(DATA_PATH)


st.markdown(
    """
    <div style="background:#FFF4E0;padding:12px 18px;border-left:5px solid #C44536;
                border-radius:4px;margin-bottom:14px;">
    <b>Clinical use disclaimer.</b> This application supports population-level
    exploratory decision-making in a research or education setting. It is
    <b>not</b> a diagnostic tool for any individual patient and must not be used
    to direct clinical care without an appropriately qualified clinician's
    independent judgement.
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("🩺 Lifestyle Risk Explorer")
st.caption("CMP7005 PRAC1 companion application")


with st.sidebar:
    st.header("Filter cohort")
    st.caption("Multi-select across lifestyle and age groups.")

    filters = {}
    labels = {
        "Salt_Intake":         "Salt intake",
        "Physical_Activity":   "Physical activity",
        "Alcohol_Consumption": "Alcohol consumption",
        "Smoking_Status":      "Smoking status",
        "Sleep_Category":      "Sleep category",
        "Age_Group":           "Age band",
    }
    for col in ["Salt_Intake", "Physical_Activity", "Alcohol_Consumption",
                "Smoking_Status", "Sleep_Category", "Age_Group"]:
        opts = LIFESTYLE_ORDERS[col]
        filters[col] = st.multiselect(labels[col], opts, default=opts)

    section = st.radio(
        "Section",
        ["1 · Patient Population Snapshot", "2 · Lifestyle Risk Explorer"],
        index=0,
    )


mask = np.ones(len(df), dtype=bool)
for col, sel in filters.items():
    if sel:
        mask &= df[col].astype(str).isin([str(v) for v in sel])
dff = df[mask]


if section.startswith("1"):
    st.subheader("Section 1 · Patient Population Snapshot")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", f"{len(df):,}")
    c2.metric("HTN prevalence", f"{df['HTN_Binary'].mean()*100:.1f}%")
    c3.metric("Median LRS", int(df["Lifestyle_Risk_Score"].median()))
    c4.metric("Any modifiable risk",
              f"{(df['Lifestyle_Risk_Score']>0).mean()*100:.1f}%")

    st.markdown("### Population characteristics")

    a, b, c = st.columns(3)
    with a:
        fig = px.histogram(df, x="Age", nbins=30,
                           color_discrete_sequence=["#4A7BA6"],
                           title="Age distribution")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        g = df["Gender"].value_counts().reset_index()
        g.columns = ["Gender", "n"]
        fig = px.pie(g, names="Gender", values="n", title="Gender",
                     color_discrete_sequence=["#4A7BA6", "#C44536"])
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c:
        fig = px.histogram(df, x="BMI", nbins=30,
                           color_discrete_sequence=["#4A7BA6"],
                           title="BMI distribution")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Data quality note")
    st.info(
        "**Preprocessing decisions reflected in these figures:**\n\n"
        "- `Alcohol_Consumption` blanks (27.4% of raw rows) are recoded to an "
        "explicit `None` category rather than imputed to a modal value.\n"
        "- Numeric columns (Sleep_Hours, Fasting_Glucose, Cholesterol, Waist, "
        "Creatinine) are median-imputed.\n"
        "- Low-missingness categorical columns (Salt_Intake, Stress_Level) are "
        "mode-imputed.\n"
        "- `Systolic_BP_mmHg`, `Diastolic_BP_mmHg`, `BP_Category` retained for "
        "descriptive analysis only, never used as predictors of `Hypertension`."
    )


else:
    st.subheader("Section 2 · Lifestyle Risk Explorer")

    base_prev = df["HTN_Binary"].mean()
    sub_prev  = dff["HTN_Binary"].mean() if len(dff) else 0.0
    ratio     = sub_prev / base_prev if base_prev else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients in filter", f"{len(dff):,}")
    c2.metric("Subgroup HTN prevalence", f"{sub_prev*100:.1f}%")
    c3.metric("Cohort baseline", f"{base_prev*100:.1f}%")
    c4.metric("Prevalence ratio vs cohort",
              f"{ratio:.2f}×",
              delta=f"{(sub_prev-base_prev)*100:+.1f} pp")

    st.markdown("### Primary panel — HTN prevalence by lifestyle variable")

    primary = st.selectbox("Choose a lifestyle variable to plot",
                           ["Salt_Intake", "Physical_Activity",
                            "Alcohol_Consumption", "Smoking_Status",
                            "Sleep_Category"],
                           index=0)

    if len(dff) > 0:
        g = prevalence_by(dff, primary).reset_index()
        g["prev_pct"] = g["prevalence"] * 100
        g["n_label"] = g["n"].apply(lambda x: f"n={int(x) if not pd.isna(x) else 0}")

        fig = px.bar(g, x=primary, y="prev_pct",
                     color_discrete_sequence=["#B23A48"],
                     labels={"prev_pct": "HTN prevalence (%)"},
                     title=f"HTN prevalence by {primary} (n={len(dff):,})",
                     text=g["n_label"])
        fig.add_hline(y=base_prev*100, line_dash="dash", line_color="grey",
                      annotation_text=f"Cohort mean {base_prev*100:.1f}%")
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No patients match the current filter.")

    st.markdown("### Secondary panel — Lifestyle cluster fingerprint")
    st.caption("Behavioural fingerprint of the filtered subset vs the whole cohort mean.")

    if len(dff) > 0:
        feat_cols = ["Salt_Code", "PA_Risk", "Alcohol_Code",
                     "Smoking_Code", "Non_Ideal_Sleep"]
        labs = ["Salt", "PA risk", "Alcohol", "Smoking", "Non-ideal sleep"]

        cohort_mean = df[feat_cols].mean()
        sub_mean    = dff[feat_cols].mean()

        radar = go.Figure()
        radar.add_trace(go.Scatterpolar(r=cohort_mean.values, theta=labs,
                                         fill="toself", name="Whole cohort",
                                         line_color="#4A7BA6"))
        radar.add_trace(go.Scatterpolar(r=sub_mean.values, theta=labs,
                                         fill="toself", name="Filtered subset",
                                         line_color="#B23A48"))
        radar.update_layout(polar=dict(radialaxis=dict(visible=True)),
                            height=400,
                            margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(radar, use_container_width=True)

    st.markdown("### People like this")
    if len(dff) > 0:
        n  = len(dff)
        p  = sub_prev * 100
        pr = ratio

        txt = (f"The current filter contains **{n:,} patients**, roughly "
               f"**{n/len(df)*100:.1f}%** of the full cohort. In this subgroup "
               f"**{p:.1f}%** carry a hypertension label, compared with the "
               f"cohort baseline of **{base_prev*100:.1f}%**. The prevalence "
               f"ratio is **{pr:.2f}×** the cohort baseline.")

        if pr > 1.2:
            txt += " This subgroup is materially **above** the cohort baseline."
        elif pr < 0.8:
            txt += " This subgroup is materially **below** the cohort baseline."
        else:
            txt += " This subgroup is close to the cohort baseline."

        st.markdown(txt)

    with st.expander("Behavioural cluster reference table"):
        st.dataframe(cluster_profile(df))
