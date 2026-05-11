# Loan Risk Clustering

A Streamlit-based loan risk analysis project using unsupervised clustering and UMAP dimensionality reduction.

## Overview

This repository builds a clustering-driven credit risk tool using the German Credit dataset from OpenML.
The application trains KMeans, DBSCAN, and HDBSCAN models on UMAP-transformed features and exposes an interactive Streamlit UI for applicant scoring.

## Features

- Data loading and feature engineering from OpenML
- Ordinal encoding of risk-related categorical fields
- Robust scaling and UMAP projection
- KMeans training with cluster risk tier assignment
- DBSCAN and HDBSCAN auto-tuning
- Streamlit frontend for applicant input and risk visualization

## Repository structure

- `app.py` - Streamlit frontend
- `train.py` - Training pipeline entry point
- `config.py` - Shared constants, paths, and feature definitions
- `core/`
  - `data_loader.py` - dataset loading, encoding, and scaling
  - `dimensionality.py` - UMAP model training and transform utilities
  - `clustering.py` - training and evaluation for KMeans, DBSCAN, HDBSCAN
- `models/`
  - `pipeline.py` - save/load pipeline and inference logic
- `ui/`
  - `input_form.py` - Streamlit form and sidebar rendering
- `utils/`
  - `charts.py` - Plotly charts used by the UI

## Setup

Use the repository virtual environment if available, or create one:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install streamlit pandas numpy scikit-learn umap-learn hdbscan plotly joblib openml
```

> If a `requirements.txt` file is added later, use `pip install -r requirements.txt`.

## Train model pipeline

Run training to download data, fit the models, and save all artifacts:

```powershell
python train.py
```

This saves model files under `models/saved/` and prepares the app for inference.

## Run the app

Launch the Streamlit UI:

```powershell
streamlit run app.py
```

## Notes

- The current code has been cleaned to remove duplicate helper logic and unused artifact files.
- `models.pipeline.labels_for_algorithm()` centralizes label mapping used by the app and UI.
- Generated Python cache directories and unused notebook files have been removed.

## Expected behavior

- The Streamlit app displays clustering maps and risk summaries
- The app supports selecting KMeans, DBSCAN, and HDBSCAN
- New applicant input is scored using the trained pipeline

## Troubleshooting

- If no trained models are found, run `python train.py` first.
- Ensure the virtual environment is activated before installing dependencies.
