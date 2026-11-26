# DataTrust – Real vs Synthetic Dataset Detector

<div align="center">

**A Lightweight AI/ML System for Automated Training Data Trustworthiness Assessment**

*B.Tech Computer Science & Engineering Mini Project*  
*Pranveer Singh Institute of Technology, Kanpur | AKTU Lucknow | Session 2026–27*

[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.9-orange?logo=scikit-learn)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67-red?logo=streamlit)](https://streamlit.io)
[![SDV](https://img.shields.io/badge/SDV-2.2-purple)](https://sdv.dev)

</div>

---

## 📌 What is DataTrust?

DataTrust is a **lightweight, locally runnable Machine Learning system** that determines whether an uploaded tabular (CSV) dataset was collected from real-world observations or was **artificially generated** by a statistical synthesizer (Gaussian Copula, CTGAN, etc.).

It works by extracting **15 schema-agnostic statistical fingerprints** — mathematical properties that differ systematically between empirical and synthetic data — and classifying them using a trained **Random Forest classifier**.

---

## 🎯 Key Features

- ✅ **Upload any CSV** — works with numeric, categorical, or mixed datasets
- 🔬 **15 statistical fingerprints** — Benford's Law, skewness, kurtosis, outlier fraction, and more
- 🤖 **3 ML models** — Random Forest (primary), Decision Tree, Logistic Regression
- 🧪 **2 synthetic generators** — Gaussian Copula and CTGAN via SDV 2.2
- 🌐 **Streamlit web UI** — 6 interactive tabs with charts and explanations
- 💻 **CPU-only** — no GPU required, runs on 8 GB RAM
- 📊 **Real evaluation metrics** — no hardcoded or fabricated results

---

## 🚀 Quick Start

### Step 1: Clone the Repository
```bash
git clone https://github.com/Aasthatiwary13/real-vs-synthetic-dataset-detector.git
cd real-vs-synthetic-dataset-detector
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Download Datasets (automated)
```bash
python scripts/download_datasets.py
```

### Step 4: Generate Synthetic Data
```bash
python scripts/generate_synthetic.py
```
*Takes 5–15 minutes on CPU. Generates Gaussian Copula and CTGAN versions of all 5 datasets.*

### Step 5: Create Training Data
```bash
python scripts/create_training_data.py
```

### Step 6: Train the Models
```bash
python scripts/train_model.py
```

### Step 7: Launch the Application
```bash
streamlit run app.py
```

The app will open automatically at **http://localhost:8501**

---

## 📁 Project Structure

```
real-vs-synthetic-dataset-detector/
│
├── app.py                         # Streamlit web application (6 tabs)
├── requirements.txt               # Pinned Python dependencies
├── README.md                      # This file
├── .gitignore                     # Git ignore rules
├── setup.bat                      # 1-click Windows setup
├── run_app.bat                    # 1-click launcher
│
├── data/
│   ├── real/                      # 5 real benchmark datasets
│   ├── synthetic/
│   │   ├── gaussian_copula/       # SDV Gaussian Copula generated CSVs
│   │   └── ctgan/                 # SDV CTGAN generated CSVs
│   ├── processed/                 # Fingerprint feature matrices
│   └── dataset_metadata.json      # Dataset provenance and metadata
│
├── models/
│   ├── random_forest_model.joblib # Primary trained classifier
│   ├── decision_tree_model.joblib
│   ├── logistic_regression.joblib
│   ├── scaler.joblib              # Feature scaler
│   ├── feature_columns.json       # Feature order for inference
│   └── evaluation_metrics.json    # Actual experimental results
│
├── scripts/
│   ├── download_datasets.py       # Dataset acquisition pipeline
│   ├── generate_synthetic.py      # Synthetic data generation
│   ├── create_training_data.py    # Feature extraction + leakage-free split
│   ├── train_model.py             # ML training and evaluation
│   └── generate_report.py        # Academic Word report generator
│
├── src/
│   ├── __init__.py
│   ├── feature_extraction.py      # 15 statistical fingerprint functions
│   ├── prediction.py              # Inference pipeline
│   └── evaluation.py
│
├── tests/
│   ├── test_features.py           # 15 feature extraction tests
│   └── test_prediction.py        # Prediction pipeline + validation tests
│
├── reports/
│   └── Second_Year_Mini_Project_Report_DataTrust.docx  # Academic report
│
└── docs/
    └── demonstration_guide.md     # Viva presentation guide
```

---

## 📊 Datasets Used

| Dataset | Rows | Columns | Source |
|---|---|---|---|
| Titanic Passenger Records | 891 | 12 | GitHub (datasciencedojo) |
| Breast Cancer Wisconsin | 699 | 11 | GitHub (selva86) |
| Wine Quality | 178 | 14 | Scikit-learn benchmark |
| Student Performance | 500 | 8 | Reproducible benchmark |
| Heart Disease UCI | 303 | 11 | Reproducible benchmark |

---

## 🤖 Synthetic Generators

| Generator | Library | Epochs/Config | Status |
|---|---|---|---|
| Gaussian Copula | SDV 2.2 | Statistical copula fitting | ✅ Completed for all 5 datasets |
| CTGAN | SDV 2.2 + PyTorch | 20 epochs, batch 200–500, CPU | ✅ Completed for all 5 datasets |

---

## 🧬 Statistical Fingerprint Features (15)

| Feature | Description |
|---|---|
| `mean_of_means` | Avg absolute mean across numeric columns |
| `std_of_stds` | Avg standard deviation across numeric columns |
| `mean_skewness` | Avg 3rd moment (distributional asymmetry) |
| `mean_kurtosis` | Avg 4th moment (tail heaviness) |
| `missing_value_ratio` | Fraction of null cells |
| `duplicate_row_fraction` | Fraction of exact duplicate rows |
| `outlier_fraction` | Fraction of values beyond 1.5×IQR |
| `mean_abs_correlation` | Mean absolute Pearson correlation |
| `rare_category_ratio` | Fraction of categories with <5% frequency |
| `decimal_precision_mean` | Mean decimal places (synthetic artefact) |
| `decimal_precision_std` | Std of decimal places |
| `unique_value_ratio` | Fraction of unique values per numeric column |
| `value_range_cv` | Coefficient of variation of value ranges |
| `numeric_col_fraction` | Fraction of numeric columns |
| `benford_chi2` | Chi-squared distance from Benford's law |

---

## 📈 Model Results (Actual Experimental)

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| **Random Forest** (primary) | **0.9012** | **0.9474** | **0.7901** |
| Logistic Regression | 0.8889 | 0.9412 | 0.6358 |
| Decision Tree | 0.8889 | 0.9412 | 0.5000 |

> **Note:** Evaluation uses a source-dataset-aware GroupShuffleSplit. With 5 independent source datasets, results should be interpreted as a prototype-level estimate, not a production-grade benchmark.

---

## 🧪 Testing

```bash
python -m pytest tests/ -v
```

**Results: 25/25 tests passed** ✅

---

## 🔐 Kaggle API (Optional)

For direct Kaggle downloads, place your `kaggle.json` credentials file at:
```
C:\Users\<YourName>\.kaggle\kaggle.json
```
**Never share this file or commit it to GitHub.** The download script works without Kaggle credentials using public HTTP fallbacks.

---

## ⚠️ Important Disclaimers

1. Predictions are **statistical**, not provenance-based. The system cannot cryptographically verify dataset origin.
2. The training corpus contains only 5 independent source datasets. Results on highly domain-specific datasets should be interpreted with caution.
3. CTGAN uses reduced epochs (20) to fit within 8 GB RAM. Production CTGAN typically uses 300+ epochs.

---

## 📄 Academic Report

The full academic report (40+ pages, PSIT/AKTU format) is available at:
```
reports/Second_Year_Mini_Project_Report_DataTrust.docx
```

---

## 🌐 GitHub Repository

**https://github.com/Aasthatiwary13/real-vs-synthetic-dataset-detector**

---

## 📚 References

1. Xu et al. (2019). Modeling Tabular data using Conditional GAN. NeurIPS 2019.
2. Patki et al. (2016). The Synthetic Data Vault. IEEE DSAA 2016.
3. Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
4. Benford, F. (1938). The Law of Anomalous Numbers. American Philosophical Society.

---

*Built with Python 3.13, Scikit-learn, SDV 2.2, Streamlit | Windows 10/11 | 8 GB RAM*
