# utils.py
# shared helpers for the Lifestyle Risk Explorer

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


SALT_MAP   = {"Low": 0, "Normal": 1, "High": 2, "Very High": 3}
PA_MAP     = {"Sedentary": 0, "Light": 1, "Moderate": 2, "Active": 3}
ALC_MAP    = {"None": 0, "Occasional": 1, "Moderate": 2, "Heavy": 3}
SMK_MAP    = {"Never": 0, "Former": 1, "Current": 2}
STRESS_MAP = {"Low": 0, "Moderate": 1, "High": 2, "Very High": 3}

LIFESTYLE_ORDERS = {
    "Salt_Intake":         ["Low", "Normal", "High", "Very High"],
    "Physical_Activity":   ["Sedentary", "Light", "Moderate", "Active"],
    "Alcohol_Consumption": ["None", "Occasional", "Moderate", "Heavy"],
    "Smoking_Status":      ["Never", "Former", "Current"],
    "Sleep_Category":      ["Short", "Normal", "Long"],
    "Age_Group":           ["<35", "35-49", "50-64", "65+"],
}


def preprocess_lifestyle(df):
    df = df.copy()

    df["Alcohol_Consumption"] = df["Alcohol_Consumption"].fillna("None")
    for c in ["Sleep_Hours", "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL",
              "Waist_Circumference_cm", "Creatinine_mg_dL"]:
        df[c] = df[c].fillna(df[c].median())
    for c in ["Salt_Intake", "Stress_Level"]:
        df[c] = df[c].fillna(df[c].mode()[0])

    df = df.drop_duplicates().reset_index(drop=True)

    df["Salt_Code"]    = df["Salt_Intake"].map(SALT_MAP)
    df["PA_Code"]      = df["Physical_Activity"].map(PA_MAP)
    df["Alcohol_Code"] = df["Alcohol_Consumption"].map(ALC_MAP)
    df["Smoking_Code"] = df["Smoking_Status"].map(SMK_MAP)
    df["Stress_Code"]  = df["Stress_Level"].map(STRESS_MAP)
    df["HTN_Binary"]   = (df["Hypertension"] == "Yes").astype(int)
    df["FamHx_Binary"] = (df["Family_History_HTN"] == "Yes").astype(int)

    df["Sleep_Category"] = pd.cut(df["Sleep_Hours"],
                                   bins=[-np.inf, 6, 8, np.inf],
                                   labels=["Short", "Normal", "Long"])
    df["Non_Ideal_Sleep"] = (df["Sleep_Category"] != "Normal").astype(int)
    df["PA_Risk"] = 3 - df["PA_Code"]

    df["Lifestyle_Risk_Score"] = (df["Salt_Code"] + df["PA_Risk"]
                                   + df["Alcohol_Code"] + df["Smoking_Code"]
                                   + df["Non_Ideal_Sleep"])

    df["Smoker_Flag"]             = (df["Smoking_Code"] >= 1).astype(int)
    df["Physical_Activity_Level"] = (df["PA_Code"] >= 2).astype(int)
    df["Age_Group"] = pd.cut(df["Age"], bins=[0, 35, 50, 65, 120],
                              labels=["<35", "35-49", "50-64", "65+"])

    feats = df[["Salt_Code", "PA_Risk", "Alcohol_Code",
                "Smoking_Code", "Non_Ideal_Sleep"]].astype(float)
    X = StandardScaler().fit_transform(feats)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["Lifestyle_Cluster"] = km.fit_predict(X)

    return df


def prevalence_by(df, col):
    g = df.groupby(col, observed=True)["HTN_Binary"].agg(["mean", "count"])
    g.columns = ["prevalence", "n"]
    if col in LIFESTYLE_ORDERS:
        g = g.reindex(LIFESTYLE_ORDERS[col])
    return g.round(4)


def cluster_profile(df):
    return (df.groupby("Lifestyle_Cluster")
              .agg(n=("HTN_Binary", "count"),
                   htn_prev=("HTN_Binary", "mean"),
                   salt=("Salt_Code", "mean"),
                   pa_risk=("PA_Risk", "mean"),
                   alcohol=("Alcohol_Code", "mean"),
                   smoking=("Smoking_Code", "mean"),
                   non_ideal_sleep=("Non_Ideal_Sleep", "mean"),
                   age=("Age", "mean"))
              .round(3))
