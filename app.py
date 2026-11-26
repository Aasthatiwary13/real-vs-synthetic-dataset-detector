"""
DataTrust – Real vs Synthetic Dataset Detector
Complete Streamlit Web Application
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

warnings.filterwarnings("ignore")

# Allow imports from project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.feature_extraction import extract_features, FEATURE_NAMES

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataTrust – Real vs Synthetic Detector",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

.main {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e) fixed;
}

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
}

/* Title Banner */
.hero-banner {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 20px;
    padding: 40px 50px;
    text-align: center;
    margin-bottom: 30px;
    box-shadow: 0 20px 60px rgba(102, 126, 234, 0.4);
}
.hero-banner h1 {
    color: white;
    font-size: 3em;
    font-weight: 800;
    margin: 0;
    letter-spacing: -1px;
}
.hero-banner p {
    color: rgba(255,255,255,0.85);
    font-size: 1.2em;
    margin-top: 10px;
}

/* Metric Cards */
.metric-card {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s, box-shadow 0.2s;
    margin: 8px;
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(102,126,234,0.3);
}
.metric-value {
    font-size: 2.4em;
    font-weight: 800;
    background: linear-gradient(90deg, #667eea, #764ba2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.metric-label {
    color: rgba(255,255,255,0.7);
    font-size: 0.9em;
    margin-top: 6px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Prediction Result Banner */
.pred-real {
    background: linear-gradient(135deg, #11998e, #38ef7d);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    color: white;
    font-size: 2em;
    font-weight: 800;
    box-shadow: 0 15px 40px rgba(56, 239, 125, 0.3);
}
.pred-synthetic {
    background: linear-gradient(135deg, #f7971e, #ffd200);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    color: #1a1a1a;
    font-size: 2em;
    font-weight: 800;
    box-shadow: 0 15px 40px rgba(255, 210, 0, 0.3);
}

/* Info boxes */
.info-box {
    background: rgba(102,126,234,0.15);
    border-left: 4px solid #667eea;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 10px 0;
    color: rgba(255,255,255,0.9);
}

/* Warning disclaimer */
.disclaimer {
    background: rgba(255, 193, 7, 0.15);
    border-left: 4px solid #FFC107;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 10px 0;
    color: rgba(255,255,255,0.9);
    font-size: 0.9em;
}

/* Section Header */
.section-header {
    font-size: 1.6em;
    font-weight: 700;
    color: white;
    border-bottom: 2px solid #667eea;
    padding-bottom: 8px;
    margin: 24px 0 16px 0;
}

.stTabs [data-baseweb="tab"] {
    color: rgba(255,255,255,0.7);
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    color: #667eea !important;
}
</style>
""", unsafe_allow_html=True)

MODELS_DIR = os.path.join(BASE_DIR, "models")


# ─── Helper: load model artifacts ────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path  = os.path.join(MODELS_DIR, "random_forest_model.joblib")
    scaler_path = os.path.join(MODELS_DIR, "scaler.joblib")
    cols_path   = os.path.join(MODELS_DIR, "feature_columns.json")
    if not all(os.path.exists(p) for p in [model_path, scaler_path, cols_path]):
        return None, None, None
    import joblib
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    with open(cols_path) as f:
        feature_cols = json.load(f)
    return model, scaler, feature_cols


@st.cache_data
def load_metrics():
    path = os.path.join(MODELS_DIR, "evaluation_metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "🏠 Home",
    "📂 Upload Dataset",
    "📊 Statistical Analysis",
    "🔬 Prediction",
    "📈 Model Performance",
    "ℹ️ About Project",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: HOME DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("""
    <div class="hero-banner">
        <h1>🔬 DataTrust</h1>
        <p>Real vs Synthetic Dataset Detector &nbsp;|&nbsp; B.Tech CSE Mini Project</p>
        <p style='font-size:0.9em; opacity:0.7'>Pranveer Singh Institute of Technology, Kanpur &nbsp;·&nbsp; AKTU Lucknow</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class="metric-card">
            <div class="metric-value">15</div>
            <div class="metric-label">Statistical Features</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""<div class="metric-card">
            <div class="metric-value">3</div>
            <div class="metric-label">ML Classifiers</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class="metric-card">
            <div class="metric-value">5</div>
            <div class="metric-label">Benchmark Datasets</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">📌 What is DataTrust?</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    <b>DataTrust</b> is a lightweight AI/ML system that determines whether an uploaded
    tabular (CSV) dataset was collected from real-world observations or was 
    <em>artificially generated</em> using statistical or machine-learning-based synthesizers.
    <br><br>
    It works by extracting a set of <b>schema-agnostic statistical fingerprints</b> — 
    mathematical properties that differ systematically between empirical and synthetic data 
    — and passing them through a trained <b>Random Forest classifier</b>.
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">✅ REAL Datasets</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        • Collected from actual observations or events<br>
        • Natural statistical irregularities (missing values, outliers)<br>
        • Follow Benford's law in many cases<br>
        • Example: Titanic passenger records, clinical trial data
        </div>""", unsafe_allow_html=True)
    with col_b:
        st.markdown('<div class="section-header">🤖 SYNTHETIC Datasets</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        • Programmatically generated using statistical models (Gaussian Copula) or 
          deep learning generative models (CTGAN, TVAE)<br>
        • Often smoother distributions, fewer anomalies<br>
        • Uniform decimal precision artefacts<br>
        • Example: Privacy-preserving dataset copies
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">🔄 How It Works</div>', unsafe_allow_html=True)
    st.markdown("""
    ```
    Upload CSV → Data Validation → Statistical Fingerprint Extraction
         ↓
    15 Fingerprint Features → Random Forest Classifier
         ↓
    Prediction: REAL (0) or SYNTHETIC (1) + Probability
    ```
    """)

    st.markdown('<div class="section-header">🛠️ Technology Stack</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**ML:** Scikit-learn, Random Forest, Decision Tree, Logistic Regression")
    with col2:
        st.info("**Synthesis:** SDV 2.2 – Gaussian Copula, CTGAN")
    with col3:
        st.info("**UI:** Streamlit · **Analysis:** Pandas, NumPy, SciPy, Matplotlib")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: UPLOAD DATASET
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown('<div class="section-header">📂 Upload Your Dataset</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    Upload a CSV file to inspect its structure, preview its contents, and begin
    statistical analysis and prediction.
    </div>""", unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drop a CSV file here or click to browse",
        type=["csv"],
        help="Upload any tabular CSV dataset for REAL vs SYNTHETIC detection",
        key="main_upload"
    )

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state["uploaded_df"] = df
            st.session_state["uploaded_filename"] = uploaded_file.name
            st.success(f"✅ File loaded: **{uploaded_file.name}** — {len(df):,} rows × {len(df.columns)} columns")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Rows", f"{len(df):,}")
            col2.metric("Columns", len(df.columns))
            col3.metric("Numeric Cols", int(df.select_dtypes(include=[np.number]).shape[1]))
            col4.metric("Missing Values", f"{df.isnull().sum().sum():,}")

            st.markdown('<div class="section-header">🔍 Data Preview (first 20 rows)</div>', unsafe_allow_html=True)
            st.dataframe(df.head(20), use_container_width=True)

            st.markdown('<div class="section-header">📋 Column Information</div>', unsafe_allow_html=True)
            col_info = pd.DataFrame({
                "Column": df.columns,
                "Type": df.dtypes.values,
                "Non-Null": df.notnull().sum().values,
                "Null Count": df.isnull().sum().values,
                "Null %": (df.isnull().mean() * 100).round(2).values,
                "Unique Values": df.nunique().values,
            })
            st.dataframe(col_info, use_container_width=True)

        except Exception as e:
            st.error(f"❌ Error reading file: {e}")
            st.markdown("""
            <div class="disclaimer">
            <b>Common issues:</b><br>
            • File is not a valid CSV (check for encoding issues or non-CSV format)<br>
            • File is empty or has no columns<br>
            • Delimiter is not a comma (try converting to standard CSV first)
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="disclaimer">
        No file uploaded yet. Please upload a CSV file to get started.<br><br>
        <b>Acceptable formats:</b> Any CSV with at least 10 rows and 2 columns.<br>
        The detector works with purely numeric, purely categorical, or mixed datasets.
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: STATISTICAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown('<div class="section-header">📊 Statistical Fingerprint Analysis</div>', unsafe_allow_html=True)

    df = st.session_state.get("uploaded_df", None)
    if df is None:
        st.warning("⚠️ Please upload a dataset in the **Upload Dataset** tab first.")
    else:
        feats = extract_features(df)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Fingerprint Table
        st.markdown("#### 🧬 Extracted Statistical Fingerprints")
        feat_df = pd.DataFrame([
            {"Feature": k, "Value": round(v, 6), "Description": {
                "mean_of_means": "Average absolute mean across numeric columns",
                "std_of_stds": "Average standard deviation across numeric columns",
                "mean_skewness": "Average skewness — measures distributional asymmetry",
                "mean_kurtosis": "Average kurtosis — measures tail heaviness",
                "missing_value_ratio": "Fraction of all cells that are missing",
                "duplicate_row_fraction": "Fraction of exact duplicate rows",
                "outlier_fraction": "Fraction of values beyond 1.5×IQR fences",
                "mean_abs_correlation": "Mean absolute Pearson correlation between columns",
                "rare_category_ratio": "Fraction of categories appearing in <5% of rows",
                "decimal_precision_mean": "Mean trailing decimal places (synthetic artefact indicator)",
                "decimal_precision_std": "Std deviation of decimal precision",
                "unique_value_ratio": "Mean fraction of unique values per numeric column",
                "value_range_cv": "Coefficient of variation of value ranges across columns",
                "numeric_col_fraction": "Fraction of columns that are numeric",
                "benford_chi2": "Chi-squared distance from Benford's first-digit law",
            }.get(k, "")
            } for k, v in feats.items()
        ])
        st.dataframe(feat_df, use_container_width=True)

        st.markdown("---")
        col_l, col_r = st.columns(2)

        # Missing Value Heatmap
        with col_l:
            st.markdown("#### 🕳️ Missing Value Map")
            null_counts = df.isnull().sum().sort_values(ascending=False)
            null_pct = (null_counts / len(df) * 100).round(2)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(range(len(null_pct[:15])), null_pct.values[:15], color="#6C63FF")
            ax.set_xticks(range(len(null_pct[:15])))
            ax.set_xticklabels(null_pct.index[:15], rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("Missing %")
            ax.set_title("Missing Value Percentage per Column")
            ax.set_facecolor("#1a1a2e")
            fig.patch.set_facecolor("#1a1a2e")
            ax.tick_params(colors="white")
            ax.yaxis.label.set_color("white")
            ax.title.set_color("white")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Distribution Skewness
        with col_r:
            st.markdown("#### 📉 Column Skewness")
            if num_cols:
                from scipy import stats as sp_stats
                skew_vals = {c: round(float(sp_stats.skew(df[c].dropna())), 3) for c in num_cols[:12] if df[c].dropna().std() > 1e-10}
                fig, ax = plt.subplots(figsize=(6, 4))
                colors = ["#ff6b6b" if abs(v) > 1 else "#6C63FF" for v in skew_vals.values()]
                ax.barh(list(skew_vals.keys()), list(skew_vals.values()), color=colors)
                ax.axvline(0, color="white", linewidth=1, linestyle="--", alpha=0.5)
                ax.set_xlabel("Skewness")
                ax.set_title("Column Skewness (|>1| = high skew, red)")
                ax.set_facecolor("#1a1a2e")
                fig.patch.set_facecolor("#1a1a2e")
                ax.tick_params(colors="white")
                ax.xaxis.label.set_color("white")
                ax.title.set_color("white")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            else:
                st.info("No numeric columns found for skewness analysis.")

        # Correlation Matrix
        if len(num_cols) >= 2:
            st.markdown("#### 🔗 Correlation Matrix")
            corr_df = df[num_cols[:12]].corr()
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm",
                        ax=ax, cbar_kws={"shrink": 0.8}, linewidths=0.5,
                        annot_kws={"size": 7})
            ax.set_title("Pearson Correlation Matrix", color="white", fontsize=13)
            ax.set_facecolor("#1a1a2e")
            fig.patch.set_facecolor("#1a1a2e")
            ax.tick_params(colors="white", labelsize=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Descriptive Stats
        st.markdown("#### 📐 Descriptive Statistics")
        if num_cols:
            st.dataframe(df[num_cols].describe().round(4), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: PREDICTION DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown('<div class="section-header">🔬 Real vs Synthetic Prediction</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="disclaimer">
    ⚠️ <b>Important Disclaimer:</b> The prediction below is based on <em>statistical patterns</em>
    learned by the classifier from training data. It cannot independently prove the original provenance 
    or authenticity of a dataset. Use this as an analytical indicator, not as a definitive proof.
    </div>""", unsafe_allow_html=True)

    df = st.session_state.get("uploaded_df", None)
    model, scaler, feature_cols = load_model()

    if df is None:
        st.warning("⚠️ Please upload a dataset in the **Upload Dataset** tab first.")
    elif model is None:
        st.error("❌ **Trained model not found.**")
        st.markdown("""
        <div class="info-box">
        <b>To train the model, run these commands from the project folder:</b><br><br>
        <code>python scripts/generate_synthetic.py</code><br>
        <code>python scripts/create_training_data.py</code><br>
        <code>python scripts/train_model.py</code>
        </div>""", unsafe_allow_html=True)
    else:
        with st.spinner("🔄 Extracting statistical fingerprints and running classifier..."):
            try:
                feats = extract_features(df)
                feat_vector = np.array([feats.get(name, 0.0) for name in feature_cols]).reshape(1, -1)
                prob = model.predict_proba(feat_vector)[0]
                pred_label = int(model.predict(feat_vector)[0])
                label_text = "REAL" if pred_label == 0 else "SYNTHETIC"
                prob_real = float(prob[0])
                prob_synth = float(prob[1])

                # Result Banner
                if pred_label == 0:
                    st.markdown(f'<div class="pred-real">✅ REAL Dataset — {prob_real*100:.1f}% confidence</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="pred-synthetic">🤖 SYNTHETIC Dataset — {prob_synth*100:.1f}% confidence</div>', unsafe_allow_html=True)

                st.markdown("---")
                col1, col2, col3 = st.columns(3)
                col1.metric("Prediction", label_text)
                col2.metric("P(REAL)", f"{prob_real*100:.2f}%")
                col3.metric("P(SYNTHETIC)", f"{prob_synth*100:.2f}%")

                # Probability gauge
                st.markdown("#### 📊 Probability Distribution")
                fig, ax = plt.subplots(figsize=(6, 1.5))
                ax.barh(["P(Real)", "P(Synthetic)"], [prob_real, prob_synth],
                        color=["#38ef7d", "#ffd200"])
                ax.set_xlim(0, 1)
                ax.set_facecolor("#1a1a2e")
                fig.patch.set_facecolor("#1a1a2e")
                ax.tick_params(colors="white")
                for i, v in enumerate([prob_real, prob_synth]):
                    ax.text(v + 0.01, i, f"{v*100:.1f}%", va="center", color="white")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

                # Feature contributions
                if hasattr(model, "feature_importances_"):
                    st.markdown("#### 🧬 Top Feature Contributions to Prediction")
                    fi = {name: float(model.feature_importances_[i])
                          for i, name in enumerate(feature_cols)}
                    top_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:8]
                    fi_df = pd.DataFrame(top_fi, columns=["Feature", "Importance"])
                    fi_df["Value in this dataset"] = [round(feats.get(f, 0.0), 5) for f, _ in top_fi]
                    st.dataframe(fi_df, use_container_width=True)

            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5: MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown('<div class="section-header">📈 Model Evaluation Results</div>', unsafe_allow_html=True)

    metrics = load_metrics()
    if metrics is None:
        st.warning("⚠️ No evaluation results found. Run the training pipeline first.")
        st.code("python scripts/train_model.py", language="bash")
    else:
        st.markdown(f"""
        <div class="info-box">
        📌 <b>Primary Model:</b> {metrics.get('primary_model', 'Random Forest')}&nbsp;&nbsp;|
        &nbsp;CV F1: <b>{metrics.get('cv_f1_mean', 0):.4f} ± {metrics.get('cv_f1_std', 0):.4f}</b>
        </div>""", unsafe_allow_html=True)

        # Comparison Table
        st.markdown("#### 🏆 Model Comparison")
        model_rows = []
        for m in metrics.get("models", []):
            model_rows.append({
                "Model": m["model_name"],
                "Accuracy": f"{m['accuracy']:.4f}",
                "Precision": f"{m['precision']:.4f}",
                "Recall": f"{m['recall']:.4f}",
                "F1-Score": f"{m['f1_score']:.4f}",
                "ROC-AUC": f"{m['roc_auc']:.4f}" if m.get("roc_auc") else "N/A",
            })
        st.dataframe(pd.DataFrame(model_rows), use_container_width=True)

        # Bar chart comparison
        fig, ax = plt.subplots(figsize=(8, 4))
        model_names = [r["Model"] for r in model_rows]
        f1_vals = [float(r["F1-Score"]) for r in model_rows]
        acc_vals = [float(r["Accuracy"]) for r in model_rows]
        x = np.arange(len(model_names))
        w = 0.35
        ax.bar(x - w/2, acc_vals, w, label="Accuracy", color="#667eea")
        ax.bar(x + w/2, f1_vals, w, label="F1-Score", color="#764ba2")
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, fontsize=10, color="white")
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score", color="white")
        ax.set_title("Accuracy vs F1-Score Comparison", color="white")
        ax.legend()
        ax.set_facecolor("#1a1a2e")
        fig.patch.set_facecolor("#1a1a2e")
        ax.tick_params(colors="white")
        ax.yaxis.label.set_color("white")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Confusion Matrix (Random Forest)
        for m in metrics.get("models", []):
            if m["model_name"] == "Random Forest" and "confusion_matrix" in m:
                st.markdown("#### 🟦 Confusion Matrix – Random Forest")
                cm = np.array(m["confusion_matrix"])
                fig, ax = plt.subplots(figsize=(4, 3))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                            xticklabels=["REAL", "SYNTHETIC"],
                            yticklabels=["REAL", "SYNTHETIC"],
                            ax=ax)
                ax.set_xlabel("Predicted", color="white")
                ax.set_ylabel("Actual", color="white")
                ax.set_title("Confusion Matrix", color="white")
                ax.set_facecolor("#1a1a2e")
                fig.patch.set_facecolor("#1a1a2e")
                ax.tick_params(colors="white")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        # Feature Importance
        if "feature_importances" in metrics:
            st.markdown("#### 🔑 Feature Importances (Random Forest)")
            fi = metrics["feature_importances"]
            top_fi = dict(list(fi.items())[:12])
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(list(top_fi.keys())[::-1], list(top_fi.values())[::-1], color="#6C63FF")
            ax.set_xlabel("Mean Decrease in Impurity", color="white")
            ax.set_title("Feature Importances", color="white")
            ax.set_facecolor("#1a1a2e")
            fig.patch.set_facecolor("#1a1a2e")
            ax.tick_params(colors="white", labelsize=9)
            ax.xaxis.label.set_color("white")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.markdown(f"""
        <div class="disclaimer">
        📌 <b>Evaluation Note:</b> {metrics.get('evaluation_notes', '')}
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6: ABOUT PROJECT
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown('<div class="section-header">ℹ️ About DataTrust</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="info-box">
        <b>Project Title:</b> A Unified Framework for Automated Training Data Trustworthiness Assessment<br><br>
        <b>Application:</b> DataTrust – Real vs Synthetic Dataset Detector<br><br>
        <b>Project Type:</b> B.Tech CSE Mini Project<br><br>
        <b>Institution:</b> Pranveer Singh Institute of Technology, Kanpur<br><br>
        <b>Affiliated University:</b> Dr. A.P.J. Abdul Kalam Technical University, Lucknow<br><br>
        <b>Session:</b> 2026–27
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-box">
        <b>Objectives:</b><br>
        1. Extract schema-agnostic statistical fingerprints from tabular datasets<br>
        2. Train lightweight ML classifiers for REAL vs SYNTHETIC classification<br>
        3. Evaluate generalization across unseen dataset sources and generators<br>
        4. Build an intuitive web interface for non-expert users<br><br>
        <b>Primary Model:</b> Random Forest Classifier (Scikit-learn)<br><br>
        <b>Synthetic Generators:</b> Gaussian Copula (SDV 2.2), CTGAN (SDV 2.2)
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">⚠️ System Limitations</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="disclaimer">
    1. The classifier is trained on a small number of independent source datasets (5 benchmarks).
       Results should be interpreted with caution on highly domain-specific datasets.<br>
    2. The prediction is statistical, not provenance-based. It cannot cryptographically verify dataset origin.<br>
    3. Very small datasets (less than 20 rows) may produce unreliable fingerprints.<br>
    4. Datasets with only one column or constant-value columns may produce zero-variance features.<br>
    5. CTGAN was trained with reduced epochs (20) to fit within 8 GB RAM constraints.
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">🚀 Future Scope</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    • Expand training to include datasets from TVAE, Variational Autoencoders, and Diffusion-based synthesizers<br>
    • Deploy as a REST API for programmatic dataset trustworthiness auditing<br>
    • Integrate SHAP (SHapley Additive Explanations) for feature attribution<br>
    • Add automated provenance watermarking and cross-reference with known dataset registries<br>
    • Extend to image, text, and time-series datasets using domain-specific fingerprints
    </div>""", unsafe_allow_html=True)
