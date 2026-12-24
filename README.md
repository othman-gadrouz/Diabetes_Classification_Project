# Diabetes Classification with R and Shiny

End-to-end binary classification project using `tidymodels` and `Shiny` on the synthetic dataset `mlbench::SynthDiabetes2`.

- **Course:** Machine Learning with R (SDBDIA3A)
- **Instructor:** Prof. Abdellah TAHIRI, Ph.D
- **Random Seed:** `2026`
- **Live Shiny App:** https://othmangadrouz.shinyapps.io/diabetes-classification-sdbdia3a/
- **Classification Threshold:** `0.40` (CV Youden's J optimal) · `0.50` reference

> **Educational disclaimer:** This project uses synthetic data (`mlbench::SynthDiabetes2`, 768 observations × 9 variables) designed to mimic the structure and missingness of the historic Pima dataset. It is **not a medical device** and must not be used for diagnosis, screening, or treatment.

## Project Structure

```text
Diabetes_Classification_Project/
├── app.R                           # Interactive Shiny application
├── train_model.R                   # Training, tuning & evaluation pipeline
├── R/
│   └── helpers.R                   # Utility functions (dirs, plot saving, metrics)
├── data/
│   ├── 01_load_dataset.R           # Loads SynthDiabetes2 & exports CSV
│   ├── SynthDiabetes2.csv          # Exported synthetic dataset
│   └── SynthDiabetes2_used.csv     # Exact dataset used in training
├── models/                         # Saved workflow, metrics, CV results & sessionInfo
├── plots/                          # Generated EDA and ROC figures
└── Diabetes_Classification_Project.Rproj
```

## Modeling Pipeline

- **Split:** 80% training / 20% held-out test (stratified on `diabetes`)
- **Resampling:** 5-fold stratified cross-validation (training data only)
- **Preprocessing recipe:** median imputation → zero-variance removal → normalization (fit inside folds)
- **Baseline models:** Logistic Regression, Decision Tree, SVM-RBF
- **Tuned models (training folds only):** Random Forest, XGBoost
- **Selection metric:** mean CV ROC-AUC
- **Held-out test threshold:** `0.50`

## Quick Start

1. **Install required packages (once):**

```r
install.packages(c(
  "tidymodels", "mlbench", "ranger", "kernlab", "rpart",
  "xgboost", "vip", "dplyr", "ggplot2", "readr",
  "pROC", "probably", "scales", "tidyr",
  "shiny", "bslib", "DT"
))
```

2. **Load and export the dataset:**

```r
source("data/01_load_dataset.R")
```

3. **Run the training and evaluation pipeline:**

```r
source("train_model.R")
```

4. **Launch the Shiny application:**

```r
shiny::runApp()
```
