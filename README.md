# FAKTRIX — AI-Based Fake News Detector

> **DOOMSNIGHT — ML Sprint 2026** · Google Developer Group On Campus, Netaji Subhash Engineering College  
> **Team Manila:** Arkadip Panja *(Team Leader)* · Dibyashree Sarkar · Sucheta Mandal

FAKTRIX is an end-to-end NLP and Machine Learning system designed to classify news articles as **REAL** or **FAKE** in real time while surfacing interpretable keyword signals and stylometric cues.

---

## Architecture Overview

1. **Data & NLP Pipeline (`src/preprocess.py`)**: Fuses headline + body text, strips URLs/HTML/publisher wire tags (preventing source leakage such as Reuters headers), and computes 8 stylometric features (uppercase ratio, exclamation density, sensationalism ratio, sentiment polarity, etc.).
2. **Tier 1 Classical ML (`src/train.py`)**: TF-IDF (uni/bigrams) + stylometric `FeatureUnion` benchmarking **Logistic Regression**, **Calibrated Passive-Aggressive Classifier**, and **Multinomial Naive Bayes** with stratified 80/20 split and cross-validation.
3. **Tier 3 Transformer Engine (`src/train_transformer.py`)**: Fine-tunes **DistilBERT** (`distilbert-base-uncased`) with AdamW and cosine learning-rate scheduling for deeper semantic understanding.
4. **Unified Inference & Explainability (`src/predict.py`)**: Automatically loads fine-tuned DistilBERT when present or falls back to the fast classical pipeline with top contributing n-gram attributions.
5. **FastAPI Backend (`api/main.py`)**: Production-ready REST endpoints (`/health`, `/predict`, `/predict/batch`).
6. **Streamlit Web UI (`app.py`)**: Interactive DOOMSNIGHT-themed credibility analyzer with risk meter and sample test buttons.

---

## Quick Start

### 1. Clone & Install
```bash
git clone <your-repo-url>
cd FAKTRIX
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Quick Demo Training (Bundled Sample Data)
```bash
python -m src.train --demo
```

### 3. Launch the Streamlit Web App
```bash
streamlit run app.py
```

### 4. Launch the FastAPI Backend
```bash
uvicorn api.main:app --reload --port 8000
```
Test an endpoint:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"title": "Central bank holds rate steady", "text": "The central bank announced on Thursday that it will maintain its benchmark lending rate."}'
```

---

## Full-Scale Dataset Training

Download the public benchmark datasets into `data/`:
- **WELFake** (72,134 articles — 35,028 Real, 37,106 Fake): [Zenodo / Kaggle](https://zenodo.org/records/4561253) → save as `data/WELFake_Dataset.csv`
- **ISOT Fake News Dataset** (44,898 articles — University of Victoria): [UVic ISOT Lab](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/) → save as `data/True.csv` and `data/Fake.csv`

Train classical ML models on WELFake or ISOT:
```bash
python -m src.train --dataset welfake --csv data/WELFake_Dataset.csv
# or
python -m src.train --dataset isot --true-csv data/True.csv --fake-csv data/Fake.csv
```

Fine-tune DistilBERT (GPU recommended, e.g., Google Colab):
```bash
python -m src.train_transformer --csv data/WELFake_Dataset.csv --epochs 3 --batch-size 16
```

---

## Running Tests
```bash
python -m unittest discover -s tests -v
```

## License
MIT License — Team Manila (2026).
