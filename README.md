# 🧠 Reddit Mental Health NLP — AI/ML Classification Project

> **Classify and analyze mental health discussions from Reddit using NLP, Machine Learning, and Deep Learning**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3-orange)](https://scikit-learn.org)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-yellow)](https://huggingface.co/transformers)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📌 Project Overview

This project applies **Natural Language Processing (NLP)** and **Machine Learning** to the [Reddit Mental Health Dataset (RMHD)](https://www.kaggle.com/datasets/entenam/reddit-mental-health-dataset) to:

- 🔍 **Classify** Reddit posts into mental health categories (anxiety, depression, PTSD, etc.)
- 📊 **Analyse** linguistic patterns across COVID-19 time periods (Pre / Mid / Post)
- 🤖 **Compare** classical ML models vs. transformer-based deep learning (BERT)
- 🖥️ **Deploy** a live Streamlit web app for real-time prediction

---

## 📂 Project Structure

```
reddit_mental_health_nlp/
├── data/
│   ├── raw/                    # Original Kaggle CSV files (download here)
│   └── processed/              # Cleaned & feature-engineered data
│
├── notebooks/
│   ├── 01_EDA.ipynb            # Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb  # Text cleaning & feature engineering
│   ├── 03_Classical_ML.ipynb   # TF-IDF + ML model comparison
│   ├── 04_Deep_Learning.ipynb  # BERT fine-tuning
│   └── 05_Results_Analysis.ipynb
│
├── src/
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── text_cleaner.py     # NLP cleaning pipeline
│   │   └── feature_engineer.py # TF-IDF, embeddings, sentiment
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classical_models.py  # LR, SVM, RF, XGBoost
│   │   └── bert_model.py        # BERT fine-tuning wrapper
│   └── utils/
│       ├── __init__.py
│       ├── visualizer.py        # Plotting functions
│       └── evaluator.py         # Metrics & reporting
│
├── app/
│   └── streamlit_app.py         # Interactive web demo
│
├── results/
│   ├── plots/                   # Saved charts
│   └── reports/                 # Model performance reports
│
├── tests/
│   └── test_preprocessing.py
│
├── requirements.txt
├── setup.py
├── config.yaml
├── train.py                     # Main training script (CLI)
├── predict.py                   # Batch prediction script
└── README.md
```

---

## 🗂️ Dataset

**Source:** [Kaggle — Reddit Mental Health Dataset](https://www.kaggle.com/datasets/entenam/reddit-mental-health-dataset)

- ~800+ manually annotated Reddit posts
- Subreddits: `r/anxiety`, `r/depression`, `r/PTSD`, `r/bipolar`, `r/schizophrenia`, `r/addiction`, `r/autism`, and more
- Time span: **Jan 2019 – Aug 2022** (Pre / Mid / Post COVID)
- Labels: Mental health category + cause annotations

### Download Data
```bash
# Option 1: Kaggle CLI
pip install kaggle
kaggle datasets download -d entenam/reddit-mental-health-dataset -p data/raw/ --unzip

# Option 2: Manual download from Kaggle → place CSVs in data/raw/
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/reddit-mental-health-nlp.git
cd reddit-mental-health-nlp
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Download Dataset
Place raw CSV files into `data/raw/`.

### 3. Run Full Training Pipeline
```bash
python train.py --model all --epochs 3 --output results/
```

### 4. Run Streamlit App
```bash
streamlit run app/streamlit_app.py
```

---

## 🤖 Models Implemented

| Model | Accuracy | F1-Score | Notes |
|-------|----------|----------|-------|
| Logistic Regression (TF-IDF) | ~78% | ~0.76 | Fast baseline |
| SVM (TF-IDF) | ~81% | ~0.79 | Strong for text |
| Random Forest | ~75% | ~0.73 | Interpretable |
| XGBoost | ~79% | ~0.77 | Gradient boosting |
| **BERT (fine-tuned)** | **~88%** | **~0.87** | Best performance |

*Metrics are approximate — actual results depend on dataset split.*

---

## 📊 Key Features

### NLP Pipeline
- HTML/URL stripping, lowercasing, punctuation removal
- Stopword removal + lemmatization (spaCy)
- Emoji/slang normalization
- Custom mental-health vocabulary handling

### Feature Engineering
- **TF-IDF** (unigrams + bigrams)
- **Sentence Embeddings** (all-MiniLM-L6-v2)
- **Sentiment scores** (VADER)
- **Readability metrics** (Flesch-Kincaid)
- **Linguistic features** (avg word length, POS ratios)

### Visualizations
- Word clouds per category
- Confusion matrices
- SHAP feature importance
- COVID timeline sentiment trends
- t-SNE embedding plots

---

## 🖥️ Streamlit App Features

- Paste any Reddit post → get instant prediction
- Shows confidence score + category breakdown
- Highlights top influential words (SHAP)
- Time-period analysis charts

---

## 📈 Results

See `results/reports/` for full classification reports and `results/plots/` for all visualisations generated during training.

---

## ⚖️ Ethics & Disclaimer

> This project is **strictly for research and educational purposes**.  
> Mental health classification models should **never** be used as a substitute for professional diagnosis.  
> All data is anonymised. If you or someone you know is struggling, please contact a mental health professional.  
> 🆘 **Crisis Helpline (US):** 988 Suicide & Crisis Lifeline — call or text **988**

---

## 📜 Citation

If you use this dataset, please cite:

```
Low, D. M., Rumker, L., Torous, J., Cecchi, G., Ghosh, S. S., & Talkar, T. (2020).
Natural Language Processing Reveals Vulnerable Mental Health Support Groups and 
Heightened Health Anxiety on Reddit During COVID-19: Observational Study.
Journal of medical Internet research, 22(10), e22635.
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE)
