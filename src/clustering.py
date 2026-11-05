# src/clustering.py
# KMeans wrapper for the lifestyle cluster
# k=4 locked to match the notebook (see commit 11 for the k=3 -> k=4 rationale)

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


CLUSTER_FEATS = ["Salt_Code", "PA_Risk", "Alcohol_Code",
                 "Smoking_Code", "Non_Ideal_Sleep"]


def fit_lifestyle_clusters(df, k=4, random_state=42):
    # returns df with a Lifestyle_Cluster column (0..k-1)
    df = df.copy()
    X = StandardScaler().fit_transform(df[CLUSTER_FEATS].astype(float))
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    df["Lifestyle_Cluster"] = km.fit_predict(X)
    return df
