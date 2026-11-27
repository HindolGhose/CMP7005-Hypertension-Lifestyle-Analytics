# CMP7005 — Hypertension Risk Analytics: A Modifiable Lifestyle Lens

**Module:** Programming for Data Analysis (CMP7005), Semester 1 2026/27
**Institution:** Cardiff Metropolitan University, School of Technologies

A primary-care dataset of 5,000 patients analysed through a modifiable-lifestyle lens to prioritise brief-intervention targets. Accompanying Streamlit application (`app/app.py`) operationalises the notebook findings as an interactive explorer.

## Headline findings

- **Salt_Intake** is the strongest single modifiable factor (chi-squared = 300.6, Cramer's V = 0.245).
- **Lifestyle_Risk_Score** (composite) beats every single variable: r = 0.339 vs best single r = 0.243.
- **Sleep is monotonic, not U-shaped** in this cohort.
- Four behavioural clusters emerge; HTN prevalence 22.4% - 41.0%.
- **Lifestyle x Age interaction**: 65+ with High LRS = 85.2% HTN vs <35 with Very Low LRS = 3.2%.

## Repository structure

```
.
├── data/        raw dataset
├── notebooks/   main analysis notebook
├── src/         preprocessing, features, clustering helpers
├── app/         Streamlit Lifestyle Risk Explorer
├── figures/     saved EDA plots
├── README.md
├── requirements.txt
└── .gitignore
```

## Running the notebook on Google Colab

1. Upload `notebooks/CMP7005_Hypertension_Lifestyle_Analysis.ipynb` to Colab.
2. Run the Setup cell; it auto-detects Colab and prompts you to upload `hypertension_dataset_5000.csv`.
3. `Runtime` -> `Run all` executes the full analysis.

## Running the notebook locally

```
pip install -r requirements.txt
jupyter notebook notebooks/CMP7005_Hypertension_Lifestyle_Analysis.ipynb
```

## Running the Streamlit application

```
pip install -r requirements.txt
streamlit run app/app.py
```

## Analytical lens

Prioritisation rather than prediction. All analyses exclude `Systolic_BP_mmHg`, `Diastolic_BP_mmHg`, and `BP_Category` from predictor sets to avoid target leakage; those columns are retained only for descriptive sanity checking.
