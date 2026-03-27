"""
ESG Text Classifier — Streamlit Demo
Loads fine-tuned DistilBERT, runs multi-label prediction,
and renders a token-level attention heatmap.
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from transformers import AutoTokenizer, AutoModel

# ── Config ───────────────────────────────────────────────────────────────────
LABEL_COLS = ['Environmental (E)', 'Social (S)', 'Governance (G)', 'Non-ESG']
LABEL_KEYS = ['E', 'S', 'G', 'non-ESG']
MODEL_DIR  = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'esg_distilbert_model'
)
DEVICE  = torch.device('cpu')
MAX_LEN = 128

LABEL_COLORS = {
    'Environmental (E)': '#2ecc71',
    'Social (S)':        '#3498db',
    'Governance (G)':    '#9b59b6',
    'Non-ESG':           '#e74c3c',
}

EXAMPLES = [
    "The company reduced its carbon emissions by 30% through renewable energy procurement "
    "and energy efficiency programs across all manufacturing sites.",

    "Our board of directors oversees the company's risk management framework and ensures "
    "full compliance with regulatory requirements and shareholder rights.",

    "We invested $12M in employee training programs and improved health and safety standards "
    "across all facilities, reducing workplace incidents by 40%.",

    "Revenue for Q3 was $4.2 billion, driven by strong performance in the North American "
    "market, exceeding analyst expectations by 8%.",

    "The company committed to achieving net-zero emissions by 2040 while the board approved "
    "a new governance framework for ESG reporting transparency.",
]


# ── Model ─────────────────────────────────────────────────────────────────────
class ESGClassifier(nn.Module):
    """
    Must match the architecture used during training exactly.
    Trained with self.encoder (not self.bert).
    """
    def __init__(self, model_name_or_path, num_labels=4, dropout=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name_or_path)
        hidden       = self.encoder.config.hidden_size
        self.drop    = nn.Dropout(dropout)
        self.clf     = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask):
        out    = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True
        )
        cls    = self.drop(out.last_hidden_state[:, 0, :])
        logits = self.clf(cls)
        return logits, out.attentions


@st.cache_resource(show_spinner='Loading model...')
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model     = ESGClassifier(MODEL_DIR)
    head_path = os.path.join(MODEL_DIR, 'classifier_head.pt')
    state     = torch.load(head_path, map_location='cpu')
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, tokenizer


# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(text, model, tokenizer, threshold=0.5):
    inputs = tokenizer(
        text, return_tensors='pt',
        max_length=MAX_LEN, truncation=True, padding=True
    )
    logits, attentions = model(inputs['input_ids'], inputs['attention_mask'])
    probs  = torch.sigmoid(logits).numpy()[0]
    preds  = (probs >= threshold).astype(int)
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    # Last layer attention averaged across heads — CLS row
    last_layer  = attentions[-1][0]      # (heads, seq, seq)
    avg_heads   = last_layer.mean(dim=0) # (seq, seq)
    cls_weights = avg_heads[0].numpy()   # what [CLS] attends to

    return probs, preds, tokens, cls_weights


# ── Attention heatmap ─────────────────────────────────────────────────────────
def render_attention_heatmap(tokens, weights):
    pairs = [
        (t, w) for t, w in zip(tokens, weights)
        if t not in ('[CLS]', '[SEP]', '[PAD]')
    ]
    if not pairs:
        return ''

    toks, wts = zip(*pairs)
    wts = np.array(wts, dtype=float)
    wts = (wts - wts.min()) / (wts.max() - wts.min() + 1e-8)

    cmap = plt.cm.YlOrRd
    html_tokens = []
    for tok, w in zip(toks, wts):
        r, g, b, _ = cmap(float(w))
        bg      = f'rgb({int(r*255)},{int(g*255)},{int(b*255)})'
        color   = '#111' if w < 0.6 else '#fff'
        display = tok.replace('##', '')
        space   = '' if tok.startswith('##') else ' '
        html_tokens.append(
            f'<span style="background:{bg};color:{color};padding:2px 4px;'
            f'border-radius:3px;margin:1px 0;display:inline-block;'
            f'font-size:14px;line-height:1.8;">{space}{display}</span>'
        )
    return ''.join(html_tokens)


# ── UI ────────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title='ESG Classifier',
        page_icon='🌱',
        layout='wide',
    )

    st.markdown("""
    <h1 style='margin-bottom:0'>🌱 ESG Text Classifier</h1>
    <p style='color:gray;margin-top:4px'>
        Fine-tuned DistilBERT · Multi-label · Environmental / Social / Governance
    </p>
    <hr style='margin:12px 0 24px'>
    """, unsafe_allow_html=True)

    col_input, col_results = st.columns([1.1, 0.9], gap='large')

    with col_input:
        st.subheader('Input')

        use_example = st.selectbox(
            'Load an example or type your own text below:',
            ['— type your own —'] + [f'{i+1}. {e[:60]}...' for i, e in enumerate(EXAMPLES)]
        )

        if use_example != '— type your own —':
            idx         = int(use_example.split('.')[0]) - 1
            default_txt = EXAMPLES[idx]
        else:
            default_txt = ''

        text = st.text_area(
            'Corporate text to classify:',
            value=default_txt,
            height=180,
            placeholder='Paste any excerpt from a sustainability report, annual report, or corporate disclosure...'
        )

        threshold = st.slider(
            'Classification threshold', 0.1, 0.9, 0.5, 0.05,
            help='Probability above which a label is predicted as positive.'
        )

        classify_btn = st.button('Classify', type='primary', use_container_width=True)

    # Load model
    try:
        model, tokenizer = load_model()
        model_loaded = True
    except Exception as e:
        model_loaded = False
        st.error(f'Could not load model from `{MODEL_DIR}`.\n\nError: {e}')

    if classify_btn and text.strip() and model_loaded:
        with st.spinner('Running inference...'):
            probs, preds, tokens, attn_weights = predict(
                text, model, tokenizer, threshold
            )

        with col_results:
            st.subheader('Predictions')

            for label, prob, pred in zip(LABEL_COLS, probs, preds):
                color  = LABEL_COLORS[label]
                active = pred == 1

                col_l, col_r = st.columns([3, 1])
                with col_l:
                    st.markdown(f"**{label}**")
                    st.progress(float(prob))
                    st.caption(f"{prob:.3f} confidence")
                with col_r:
                    if active:
                        st.success("POSITIVE")
                    else:
                        st.empty()
                st.divider()
        # Attention heatmap
        st.markdown('---')
        st.subheader('Attention heatmap')
        st.caption(
            'Token highlighting shows where the model focused. '
            'Darker/redder = higher attention weight from the [CLS] token.'
        )

        heatmap_html = render_attention_heatmap(tokens, attn_weights)
        st.markdown(
            f'<div style="line-height:2.2;padding:16px;background:#fafafa;'
            f'border-radius:10px;border:1px solid #eee">{heatmap_html}</div>',
            unsafe_allow_html=True
        )

        with st.expander('Raw attention scores per token'):
            pairs = [
                (t, w) for t, w in zip(tokens, attn_weights)
                if t not in ('[CLS]', '[SEP]', '[PAD]')
            ]
            if pairs:
                toks, wts = zip(*pairs)
                df = pd.DataFrame({
                    'token':            list(toks),
                    'attention_weight': np.round(list(wts), 4)
                })
                df = df.sort_values('attention_weight', ascending=False).reset_index(drop=True)
                st.dataframe(df, use_container_width=True, height=250)

    elif classify_btn and not text.strip():
        st.warning('Please enter some text first.')

    st.markdown("""
    <hr style='margin-top:40px'>
    <p style='color:gray;font-size:12px;text-align:center'>
        Built with DistilBERT · HuggingFace Transformers · Streamlit ·
        <a href='https://github.com/BenBrahimMazen/esg-classifier' target='_blank'>GitHub</a>
    </p>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()