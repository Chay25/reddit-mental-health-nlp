from setuptools import setup, find_packages

setup(
    name="reddit-mental-health-nlp",
    version="1.0.0",
    description="NLP & ML classification of Reddit mental health posts",
    author="Your Name",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "nltk>=3.8.1",
        "spacy>=3.7.0",
        "vaderSentiment>=3.3.2",
        "transformers>=4.36.0",
        "torch>=2.0.0",
        "sentence-transformers>=2.2.2",
        "streamlit>=1.28.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.13.0",
        "plotly>=5.17.0",
        "pyyaml>=6.0",
        "joblib>=1.3.0",
    ],
)
