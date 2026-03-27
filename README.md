# 🌱 ESG Text Classifier

Multi-label classification of corporate text into **Environmental (E)**, **Social (S)**, **Governance (G)**, and **Non-ESG** categories using fine-tuned DistilBERT and FinBERT.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow)](https://huggingface.co)
[![Streamlit](https://img.shields.io/badge/Streamlit-Demo-red)](https://streamlit.io)

---

## Overview

ESG (Environmental, Social, Governance) analysis of corporate disclosures is a core task at asset managers, ratings agencies, and consulting firms. This project fine-tunes transformer models to automatically classify text excerpts from sustainability reports, annual reports, and corporate communications.

**Key design choices:**
- **Multi-label** — a single excerpt can belong to E, S, and G simultaneously
- **Three models compared** — TF-IDF baseline, DistilBERT, and FinBERT (finance domain-adapted)
- **Attention visualization** — token-level heatmaps showing which words drove the prediction
- **Streamlit demo** — interactive app for live inference

---
## Demo

![Predictions](screenshots/app_predictions.PNG)
*Multi-label predictions with confidence scores for a Social (S) text excerpt*

![Attention Heatmap](screenshots/app_heatmap.PNG)
*Token-level attention heatmap — redder tokens received higher attention weight*

## Results

| Model | Micro F1 | Macro F1 |
|-------|----------|----------|
| TF-IDF + Logistic Regression (baseline) | 0.6634 | 0.5 |
| DistilBERT fine-tuned (`distilbert-base-uncased`) | 0.773 | 0.722 |
| **FinBERT fine-tuned** (`ProsusAI/finbert`) | 0.766 | 0.7224 |



---

## Project Structure

```
esg-classifier/
├── notebooks/
│   └── esg_training.ipynb       # Full training pipeline (Kaggle GPU)
├── app/
│   └── app.py                   # Streamlit demo
├── models/
│   └── esg_distilbert_model/    # Downloaded model weights (after Kaggle training)
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/yourusername/esg-classifier.git
cd esg-classifier
pip install -r requirements.txt
```

### 2. Train (on Kaggle)

1. Go to [kaggle.com](https://kaggle.com) → Create Notebook
2. Add the ESG dataset
3. Upload `notebooks/esg_training.ipynb`
4. Settings → Accelerator → **GPU T4 x2**
5. Save Version → **Save & Run All (Commit)**
6. After completion: Output tab → download `esg_distilbert_model/` → place in `models/`

### 3. Run the demo

```bash
streamlit run app/app.py
```

---

## Methodology

### Data
- **Train**: 26,750 labeled corporate text excerpts
- **Validation**: 15% stratified split (~4,012 samples)
- **Test**: 2,000 unlabeled samples
- **Labels**: Binary indicators for E, S, G, non-ESG (multi-label)
- **Source**: Kaggle ESG Text Classification competition

### Preprocessing
- Light cleaning (whitespace normalization, non-ASCII removal)
- WordPiece tokenization via HuggingFace AutoTokenizer
- Max sequence length: 128 tokens (covers 95%+ of samples, 2× faster than 256)

### Model Architecture

```
Input text
    ↓
Tokenizer (WordPiece)
    ↓
DistilBERT / FinBERT encoder → [CLS] token representation
    ↓
Dropout (p=0.3)
    ↓
Linear layer (hidden_size → 4)
    ↓
Sigmoid activation → per-label probabilities
    ↓
Threshold (0.5) → binary predictions
```

**Loss**: `BCEWithLogitsLoss` — correct for multi-label (independent per-label binary cross-entropy)

### Training
- Optimizer: AdamW (lr=2e-5, weight_decay=0.01)
- Schedule: Linear warmup (10% of steps) + linear decay
- Gradient clipping: max_norm=1.0
- Epochs: 4 | Batch size: 32
- Hardware: Kaggle GPU T4 x2

### Evaluation
- Per-label F1, micro/macro F1 averages
- Per-label ROC-AUC
- Confusion matrices per label
- Error analysis (false positives / false negatives with confidence scores)

### Attention Visualization
Extracts attention weights from the last encoder layer, averaged across all heads. The [CLS] token's attention row shows which tokens most influenced the classification decision. Rendered as a color-coded token heatmap in the Streamlit app (yellow → red = low → high attention).

---

## Why DistilBERT + FinBERT?

**DistilBERT** (`distilbert-base-uncased`) is a distilled version of BERT — 40% smaller, 60% faster at inference, retains 97% of BERT's language understanding. Ideal for deployment and rapid iteration.

**FinBERT** (`ProsusAI/finbert`) extends BERT with pre-training on financial text — earnings calls, SEC filings, and analyst reports. ESG disclosures use financial and regulatory language that FinBERT understands better than generic models, making it the stronger performer on this task.

---

## Tech Stack

- **PyTorch** — training loop, custom Dataset/DataLoader
- **HuggingFace Transformers** — DistilBERT, FinBERT, tokenizers
- **scikit-learn** — baseline model, evaluation metrics
- **Streamlit** — interactive demo with attention heatmap
- **Matplotlib / Seaborn** — EDA and training curves
- **Kaggle** — GPU training environment (T4 x2)

---

## Dataset

[ESG Text Classification — Kaggle Competition](https://www.kaggle.com/)

---

