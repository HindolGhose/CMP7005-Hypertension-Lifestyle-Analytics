# src/features.py
# standalone feature-engineering helpers
# these mirror what preprocess_lifestyle does but let you apply a single
# transform to a dataframe you've already partly processed.

import numpy as np
import pandas as pd


def add_sleep_category(df):
    # short <6, normal 6-8, long >8 (ESH 2023)
    df = df.copy()
    df["Sleep_Category"] = pd.cut(df["Sleep_Hours"],
                                  bins=[-np.inf, 6, 8, np.inf],
                                  labels=["Short", "Normal", "Long"])
    df["Non_Ideal_Sleep"] = (df["Sleep_Category"] != "Normal").astype(int)
    return df


def add_lifestyle_risk_score(df):
    # equal-weighted sum of 5 lifestyle components
    # requires the ordinal codes to already exist
    df = df.copy()
    df["PA_Risk"] = 3 - df["PA_Code"]
    df["Lifestyle_Risk_Score"] = (
        df["Salt_Code"] + df["PA_Risk"] + df["Alcohol_Code"]
        + df["Smoking_Code"] + df["Non_Ideal_Sleep"]
    )
    return df


def add_age_group(df):
    df = df.copy()
    df["Age_Group"] = pd.cut(df["Age"], bins=[0, 35, 50, 65, 120],
                             labels=["<35", "35-49", "50-64", "65+"])
    return df
