"""
app/components/model_loader.py
-------------------------------
Cached model loading + inference utilities shared across all Streamlit pages.
Handles both transformer models and BiLSTM-CRF.
"""

import json
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
APP_DIR    = pathlib.Path(__file__).parent.parent
ROOT       = APP_DIR.parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results" / "metrics"

# ─── Label maps ───────────────────────────────────────────────────────────────
LABEL_MAP = {
    0: "O",
    1: "B-Chemical",
    2: "I-Chemical",
    3: "B-Disease",
    4: "I-Disease",
}
LABEL2ID     = {v: k for k, v in LABEL_MAP.items()}
IGNORE_INDEX = -100
NUM_LABELS   = 5

MODEL_REGISTRY = {
    "BERT":        "bert-base-cased",
    "BioBERT":     "dmis-lab/biobert-base-cased-v1.2",
    "PubMedBERT":  "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
}

MODEL_META = {
    "BiLSTM-CRF": {"params": "~2M",  "domain": "General",    "type": "Classical DL"},
    "BERT":        {"params": "110M", "domain": "General",    "type": "Transformer"},
    "BioBERT":     {"params": "110M", "domain": "Biomedical", "type": "Transformer"},
    "PubMedBERT":  {"params": "110M", "domain": "PubMed",     "type": "Transformer"},
}

ENTITY_COLORS = {
    "Chemical": {"bg": "rgba(14,165,233,0.18)", "fg": "#38BDF8",
                 "border": "rgba(14,165,233,0.5)", "cls": "entity-chemical"},
    "Disease":  {"bg": "rgba(239,68,68,0.18)",  "fg": "#F87171",
                 "border": "rgba(239,68,68,0.5)",  "cls": "entity-disease"},
}


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS LOADING (no model needed)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_all_training_results() -> Dict:
    """Load saved training metrics JSON for all models."""
    files = {
        "BiLSTM-CRF": "bilstm_crf_results.json",
        "BERT":        "bert_results.json",
        "BioBERT":     "biobert_results.json",
        "PubMedBERT":  "pubmedbert_results.json",
    }
    results = {}
    for name, fname in files.items():
        path = RESULTS_DIR / fname
        if path.exists():
            with open(path) as f:
                results[name] = json.load(f)
    return results


@st.cache_data
def load_error_analysis() -> Dict:
    """Load saved error analysis JSON for all models."""
    files = {
        "BiLSTM-CRF": "error_analysis_bilstm_crf.json",
        "BERT":        "error_analysis_bert.json",
        "BioBERT":     "error_analysis_biobert.json",
        "PubMedBERT":  "error_analysis_pubmedbert.json",
    }
    analyses = {}
    for name, fname in files.items():
        path = RESULTS_DIR / fname
        if path.exists():
            with open(path) as f:
                analyses[name] = json.load(f)
    return analyses


def get_metric(results_dict: Dict, key: str, entity: Optional[str] = None) -> float:
    test = results_dict.get("test", results_dict)
    if entity:
        rep = test.get("report", {})
        ent = rep.get(entity, rep.get(f"B-{entity}", {}))
        return float(ent.get("f1-score", 0))
    return float(test.get(key, 0))


# ══════════════════════════════════════════════════════════════════════════════
# TRANSFORMER MODEL LOADING + INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_transformer(model_key):

    model_map = {
        "bert": "bert-base-cased",
        "biobert": "dmis-lab/biobert-base-cased-v1.2",
        "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    }

    base_model = model_map.get(model_key)

    if base_model is None:
        print("❌ Unknown model key:", model_key)
        return None, None

    model_path = MODEL_DIR / "transformers" / f"{model_key}_best.pt"
    print("📂 Loading:", model_path)

    if not model_path.exists():
        print("❌ Model file not found")
        return None, None

    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model)

        model = AutoModelForTokenClassification.from_pretrained(
            base_model,
            num_labels=NUM_LABELS
        )

        state_dict = torch.load(model_path, map_location="cpu")

        # 🔥 IMPORTANT : strict=False
        model.load_state_dict(state_dict, strict=False)

        model.eval()

        print("✅ Model loaded successfully")

        return tokenizer, model

    except Exception as e:
        print("❌ ERROR LOADING MODEL:", e)
        return None, None
    print("🔍 Looking for:", model_path.resolve())
    print("📁 Exists?", model_path.exists())


def transformer_predict(
        
    text: str,
    tokenizer,
    model,
    confidence_threshold: float = 0.0,
    
) -> List[Dict]:
    """
    Run transformer NER on raw text.

    Returns list of dicts:
        {word, label, score, is_uncertain}
    """
    # Tokenize keeping word-piece mapping
    encoding = tokenizer(
        text.split(),
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    with torch.no_grad():
        outputs = model(**encoding)

    logits      = outputs.logits[0]                        # (L, num_labels)
    probs       = F.softmax(logits, dim=-1)                # (L, num_labels)
    pred_ids    = torch.argmax(probs, dim=-1).tolist()     # (L,)
    pred_scores = probs.max(dim=-1).values.tolist()        # (L,)

    word_ids   = encoding.word_ids(batch_index=0)
    words      = text.split()
    results    = []
    prev_word  = None

    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is None or word_idx == prev_word:
            prev_word = word_idx
            continue
        label = LABEL_MAP[pred_ids[token_idx]]
        score = pred_scores[token_idx]
        results.append({
            "word":         words[word_idx],
            "label":        label,
            "score":        round(score, 4),
            "is_uncertain": score < confidence_threshold and label != "O",
        })
        prev_word = word_idx

    return results


# ══════════════════════════════════════════════════════════════════════════════
# BILSTM-CRF LOADING + INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_bilstm():
    """Load BiLSTM-CRF model and vocab (cached)."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))

    ckpt       = MODEL_DIR / "bilstm_crf" / "best_model.pt"
    vocab_path = ROOT / "data" / "processed" / "vocab.json"

    if not ckpt.exists() or not vocab_path.exists():
        return None, None

    try:
        from train_bilstm import BiLSTM_CRF

        with open(vocab_path) as f:
            vocab = json.load(f)

        model = BiLSTM_CRF(
            vocab_size    = len(vocab),
            embedding_dim = 128,
            hidden_dim    = 256,
            num_labels    = NUM_LABELS,
            num_layers    = 2,
            dropout       = 0.0,   # eval mode
            pad_idx       = vocab["<PAD>"],
        )
        model.load_state_dict(
            torch.load(str(ckpt), map_location="cpu", weights_only=True)
        )
        model.eval()
        return model, vocab
    except Exception as e:
        st.warning(f"Could not load BiLSTM-CRF: {e}")
        return None, None


def bilstm_predict(
    text: str,
    model,
    vocab: Dict,
    confidence_threshold: float = 0.0,
) -> List[Dict]:
    """
    Run BiLSTM-CRF NER on raw text.

    Note: CRF gives hard labels (no per-token probabilities).
    We approximate confidence using the emission softmax scores.
    """
    words      = text.split()
    UNK_IDX    = vocab.get("<UNK>", 1)
    token_ids  = [vocab.get(w.lower(), UNK_IDX) for w in words]
    input_ids  = torch.tensor([token_ids], dtype=torch.long)
    lengths    = torch.tensor([len(token_ids)], dtype=torch.long)

    with torch.no_grad():
        # Get emission scores for confidence approximation
        emb        = model.dropout(model.embedding(input_ids))
        lstm_out, _ = model.bilstm(emb)
        emissions  = model.fc(model.dropout(lstm_out))[0]   # (L, C)
        probs      = F.softmax(emissions, dim=-1)            # (L, C)
        scores     = probs.max(dim=-1).values.tolist()

        # CRF decode (Viterbi — most probable sequence)
        mask    = torch.ones(1, len(token_ids), dtype=torch.bool)
        decoded = model.crf.decode(emissions.unsqueeze(0), mask=mask)[0]

    results = []
    for i, (word, pred_id, score) in enumerate(zip(words, decoded, scores)):
        label = LABEL_MAP[pred_id]
        results.append({
            "word":         word,
            "label":        label,
            "score":        round(score, 4),
            "is_uncertain": score < confidence_threshold and label != "O",
        })
    return results


# ══════════════════════════════════════════════════════════════════════════════
# ENTITY SPAN EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_entity_spans(predictions: List[Dict]) -> List[Dict]:
    """
    Merge BIO token predictions into entity spans.

    Returns list of:
        {text, type, start_word, end_word, score, is_uncertain}
    """
    spans = []
    i = 0
    while i < len(predictions):
        tok = predictions[i]
        if tok["label"].startswith("B-"):
            etype = tok["label"][2:]
            start = i
            scores = [tok["score"]]
            j = i + 1
            while j < len(predictions) and predictions[j]["label"] == f"I-{etype}":
                scores.append(predictions[j]["score"])
                j += 1
            avg_score = float(np.mean(scores))
            spans.append({
                "text":       " ".join(p["word"] for p in predictions[start:j]),
                "type":       etype,
                "start_word": start,
                "end_word":   j,
                "score":      round(avg_score, 4),
                "is_uncertain": any(p["is_uncertain"] for p in predictions[start:j]),
            })
            i = j
        else:
            i += 1
    return spans


# ══════════════════════════════════════════════════════════════════════════════
# HTML RENDERING
# ══════════════════════════════════════════════════════════════════════════════

def render_ner_html(predictions: List[Dict], show_scores: bool = False) -> str:
    """
    Build annotated HTML from token-level predictions.
    Groups BIO spans into highlighted entity blocks.
    """
    tokens = []
    i = 0
    while i < len(predictions):
        tok = predictions[i]
        label = tok["label"]

        if label.startswith("B-"):
            etype = label[2:]
            col   = ENTITY_COLORS.get(etype, ENTITY_COLORS["Chemical"])
            span_tokens = [tok]
            j = i + 1
            while j < len(predictions) and predictions[j]["label"] == f"I-{etype}":
                span_tokens.append(predictions[j])
                j += 1

            span_text  = " ".join(t["word"] for t in span_tokens)
            avg_score  = float(np.mean([t["score"] for t in span_tokens]))
            uncertain  = any(t["is_uncertain"] for t in span_tokens)
            badge_cls  = "entity-uncertain" if uncertain else col["cls"]
            badge_type = f"⚠ {etype}" if uncertain else etype

            score_html = (
                f'<span style="font-size:0.7rem;color:#64748B;margin-left:3px;">'
                f'{avg_score:.2f}</span>'
            ) if show_scores else ""

            tokens.append(
                f'<span class="ner-entity-wrap" style="'
                f'background:{col["bg"]};'
                f'border:1px solid {col["border"]};'
                f'border-radius:6px;padding:1px 4px;margin:0 2px;">'
                f'{span_text}'
                f'<span class="entity-badge {badge_cls}">{badge_type}</span>'
                f'{score_html}'
                f'</span>'
            )
            i = j
        else:
            tokens.append(f'<span>{tok["word"]}</span>')
            i += 1

    return f'<div class="ner-output">{" ".join(tokens)}</div>'
