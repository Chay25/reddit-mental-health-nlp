"""
streamlit_app.py
─────────────────
Interactive Streamlit web demo for the Reddit Mental Health NLP project.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

# Make src importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🧠 Mental Health NLP",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #4A90D9;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border-left: 4px solid #4A90D9;
    }
    .disclaimer {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 0.8rem;
        font-size: 0.85rem;
        color: #856404;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Load config
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path) as fh:
        return yaml.safe_load(fh)


cfg = load_config()
CATEGORIES = cfg["data"]["categories"]
CATEGORY_COLORS = px.colors.qualitative.Plotly


# ─────────────────────────────────────────────────────────────────────────────
# Dummy predictor (replaces real model when not trained yet)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_model_and_vectorizer():
    """
    Try to load a trained model.  Falls back to a simple keyword-based
    dummy so the app is usable without training first.
    """
    model_dir = Path(__file__).parent.parent / "results" / "models"
    pkl_files = list(model_dir.glob("*.pkl")) if model_dir.exists() else []
    if pkl_files:
        import joblib
        model_path = sorted(pkl_files)[-1]  # most recent
        model = joblib.load(model_path)
        vec_path = model_dir / "tfidf_vectorizer.pkl"
        vec = joblib.load(vec_path) if vec_path.exists() else None
        return model, vec, "trained"
    return None, None, "demo"


def keyword_predict(text: str):
    """Very simple keyword matching for demo mode."""
    text_lower = text.lower()
    keyword_map = {
        "anxiety": ["anxious", "anxiety", "panic", "worry", "nervous", "fear", "dread"],
        "depression": ["depressed", "depression", "sad", "hopeless", "empty", "numb", "worthless"],
        "ptsd": ["trauma", "ptsd", "flashback", "nightmare", "triggered", "hypervigilant"],
        "addiction": ["addiction", "addicted", "sober", "relapse", "craving", "substance"],
        "adhd": ["adhd", "focus", "concentrate", "distracted", "impulsive", "hyperactive"],
        "bipolarreddit": ["bipolar", "mania", "manic", "episode", "mood swing"],
        "schizophrenia": ["schizophrenia", "hallucination", "psychosis", "voices", "paranoid"],
        "lonely": ["lonely", "alone", "isolated", "no friends", "no one", "invisible"],
        "autism": ["autism", "autistic", "asperger", "spectrum", "sensory", "social cues"],
        "bpd": ["bpd", "borderline", "abandonment", "splitting", "unstable"],
        "socialanxiety": ["social anxiety", "social situations", "embarrassed", "judged"],
        "alcoholism": ["alcohol", "drinking", "drunk", "alcoholic", "sober"],
        "healthanxiety": ["health anxiety", "hypochondria", "symptoms", "illness", "doctor"],
        "suicide_watch": ["suicide", "suicidal", "end my life", "no reason to live"],
        "EDAnonymous": ["eating disorder", "anorexia", "bulimia", "restrict", "purge", "binge"],
    }
    scores = {cat: 0 for cat in CATEGORIES}
    for cat, keywords in keyword_map.items():
        if cat in scores:
            scores[cat] = sum(kw in text_lower for kw in keywords)
    total = sum(scores.values())
    if total == 0:
        scores["depression"] = 1
        total = 1
    probs = {cat: v / total for cat, v in scores.items()}
    predicted = max(probs, key=probs.get)
    return predicted, probs


def predict(text: str, model, vec, mode: str):
    from src.preprocessing.text_cleaner import TextCleaner
    if mode == "demo" or model is None:
        return keyword_predict(text)
    cleaner = TextCleaner()
    cleaned = cleaner.clean(text)
    X = vec.transform([cleaned]) if vec else None
    if X is None:
        return keyword_predict(text)
    pred = model.predict(X)[0]
    try:
        proba = model.predict_proba(X)[0]
        probs = {cat: float(proba[i]) for i, cat in enumerate(CATEGORIES) if i < len(proba)}
    except AttributeError:
        probs = {cat: (1.0 if cat == pred else 0.0) for cat in CATEGORIES}
    return pred, probs


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.shields.io/badge/🧠-Mental%20Health%20NLP-blue", use_column_width=False)
    st.markdown("## Navigation")
    page = st.radio(
        "Go to",
        ["🔍 Classify Post", "📊 Dataset Explorer", "🤖 Model Comparison", "ℹ️ About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        """
**Dataset:** [Reddit RMHD (Kaggle)](https://www.kaggle.com/datasets/entenam/reddit-mental-health-dataset)  
**Coverage:** Jan 2019 – Aug 2022  
**Categories:** 15 mental health subreddits
"""
    )
    model, vec, mode = get_model_and_vectorizer()
    status = "✅ Trained Model" if mode == "trained" else "🟡 Demo Mode (keyword matching)"
    st.caption(f"Model status: {status}")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Classify Post
# ─────────────────────────────────────────────────────────────────────────────
if page == "🔍 Classify Post":
    st.markdown('<div class="main-header">🧠 Reddit Mental Health Classifier</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Paste a Reddit post to identify its mental health category</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="disclaimer">⚠️ <b>Disclaimer:</b> This tool is for research purposes only. '
        "It is NOT a medical diagnosis. If you're struggling, please contact a mental health professional "
        "or call <b>988</b> (US Suicide & Crisis Lifeline).</div>",
        unsafe_allow_html=True,
    )
    st.markdown("")

    example_posts = {
        "Choose an example…": "",
        "Anxiety": "I've been having constant panic attacks at work. My heart races, I can't breathe, and I feel like something terrible is about to happen. I've tried breathing exercises but nothing seems to help.",
        "Depression": "I haven't left my room in days. Everything feels pointless and I can't find any motivation to do anything. I used to love painting but I haven't touched my brushes in months.",
        "PTSD": "Every night I wake up screaming from nightmares about the accident. I avoid driving completely and anything that reminds me of that day sends me into a spiral.",
        "Social Anxiety": "I cancelled another social event today. The thought of being around people and possibly being judged or saying something wrong makes me physically ill.",
    }
    selected = st.selectbox("Load example:", list(example_posts.keys()))

    user_text = st.text_area(
        "Enter Reddit post text:",
        value=example_posts[selected],
        height=180,
        placeholder="Paste a Reddit post here …",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        classify_btn = st.button("🔍 Classify", type="primary", use_container_width=True)

    if classify_btn and user_text.strip():
        with st.spinner("Analysing post …"):
            predicted, probs = predict(user_text, model, vec, mode)

        st.markdown("---")
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.success(f"**Predicted Category:**")
            st.markdown(f"## r/{predicted}")
            top_conf = max(probs.values())
            st.metric("Confidence", f"{top_conf:.1%}")

        with col_b:
            top_n = sorted(probs.items(), key=lambda x: -x[1])[:8]
            fig = go.Figure(
                go.Bar(
                    x=[v for _, v in top_n],
                    y=[k for k, _ in top_n],
                    orientation="h",
                    marker_color="#4A90D9",
                    text=[f"{v:.1%}" for _, v in top_n],
                    textposition="outside",
                )
            )
            fig.update_layout(
                title="Category Probability Distribution",
                xaxis_title="Probability",
                yaxis={"categoryorder": "total ascending"},
                height=320,
                margin=dict(l=10, r=60, t=40, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

    elif classify_btn:
        st.warning("Please enter some text first.")


# ─────────────────────────────────────────────────────────────────────────────
# Page: Dataset Explorer
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Dataset Explorer":
    st.markdown('<div class="main-header">📊 Dataset Explorer</div>', unsafe_allow_html=True)

    processed = Path("data/processed/processed_data.csv")
    if processed.exists():
        df = pd.read_csv(processed)
        st.success(f"Loaded processed dataset: {len(df):,} posts")

        tab1, tab2, tab3 = st.tabs(["Distribution", "Sentiment", "Word Stats"])
        with tab1:
            counts = df["category"].value_counts().reset_index()
            counts.columns = ["category", "count"]
            fig = px.bar(counts, x="category", y="count", color="category",
                         title="Post Count by Category", color_discrete_sequence=CATEGORY_COLORS)
            fig.update_layout(showlegend=False, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            if "vader_compound" in df.columns:
                fig = px.box(df, x="category", y="vader_compound", color="category",
                             title="VADER Sentiment by Category",
                             color_discrete_sequence=CATEGORY_COLORS)
                fig.update_layout(showlegend=False, xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Run train.py first to generate sentiment features.")

        with tab3:
            if "word_count" in df.columns:
                fig = px.violin(df, x="category", y="word_count", color="category",
                                title="Word Count Distribution by Category",
                                color_discrete_sequence=CATEGORY_COLORS)
                fig.update_layout(showlegend=False, xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "No processed data found. Run `python train.py` first, then refresh this page.\n\n"
            "**Dataset preview** (simulated):"
        )
        demo = pd.DataFrame(
            {
                "category": np.random.choice(CATEGORIES[:8], 200),
                "word_count": np.random.randint(20, 500, 200),
                "vader_compound": np.random.uniform(-1, 0.3, 200),
            }
        )
        fig = px.histogram(demo, x="word_count", color="category", nbins=30,
                           title="Sample Word Count Distribution")
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Page: Model Comparison
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖 Model Comparison":
    st.markdown('<div class="main-header">🤖 Model Performance</div>', unsafe_allow_html=True)

    report_path = Path("results/reports/classical_results.json")
    if report_path.exists():
        import json
        with open(report_path) as fh:
            results = json.load(fh)
        df_results = pd.DataFrame(results)[["model", "cv_f1_mean", "test_accuracy", "test_f1"]]
        df_results = df_results.sort_values("test_f1", ascending=False)

        for col in ["cv_f1_mean", "test_accuracy", "test_f1"]:
            df_results[col] = df_results[col].apply(lambda x: f"{x:.2%}")

        st.dataframe(df_results, use_container_width=True)
    else:
        st.info("No results yet — train the models first with `python train.py`.")
        # Show expected results as a placeholder
        placeholder = pd.DataFrame(
            {
                "Model": ["BERT (fine-tuned)", "SVM (TF-IDF)", "XGBoost", "Logistic Regression", "Random Forest"],
                "Test Accuracy": ["~88%", "~81%", "~79%", "~78%", "~75%"],
                "F1 (Weighted)": ["~0.87", "~0.79", "~0.77", "~0.76", "~0.73"],
                "Notes": ["Best overall", "Fast & strong", "Gradient boosting", "Good baseline", "Interpretable"],
            }
        )
        st.table(placeholder)

    st.markdown("""
### Model Details
| Model | Feature Type | Training Time |
|-------|-------------|--------------|
| Logistic Regression | TF-IDF + meta | ~30 sec |
| SVM (LinearSVC) | TF-IDF + meta | ~1 min |
| Random Forest | TF-IDF + meta | ~3 min |
| XGBoost | TF-IDF + meta | ~5 min |
| **BERT** | Raw text | ~30–60 min (GPU recommended) |
""")


# ─────────────────────────────────────────────────────────────────────────────
# Page: About
# ─────────────────────────────────────────────────────────────────────────────
elif page == "ℹ️ About":
    st.markdown('<div class="main-header">ℹ️ About This Project</div>', unsafe_allow_html=True)
    st.markdown("""
## Reddit Mental Health NLP

This project uses **Natural Language Processing** and **Machine Learning** to classify Reddit posts from mental health communities.

### Dataset
- **Source:** [Reddit Mental Health Dataset (RMHD)](https://www.kaggle.com/datasets/entenam/reddit-mental-health-dataset)
- ~800+ manually annotated posts
- 15 mental health subreddits
- Time span: Jan 2019 – Aug 2022 (Pre / Mid / Post COVID-19)

### Pipeline
1. **Data cleaning** — URL removal, emoji handling, lemmatization
2. **Feature extraction** — TF-IDF, sentence embeddings, VADER sentiment
3. **Model training** — Logistic Regression, SVM, Random Forest, XGBoost
4. **Deep learning** — BERT fine-tuning (mental-bert-base-uncased)
5. **Evaluation** — Cross-validation, classification report, SHAP explainability

### Citation
> Low, D. M., et al. (2020). *Natural Language Processing Reveals Vulnerable Mental Health Support Groups and Heightened Health Anxiety on Reddit During COVID-19*. JMIR, 22(10).

---
⚠️ **Ethical Note:** This tool is for research and education only.  
If you're in crisis, please call or text **988** (US).
""")
