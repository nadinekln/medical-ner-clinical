from __future__ import annotations

import html
from typing import Any

import torch

from .config import ID2LABEL, NUM_LABELS, TRANSFORMERS


def _load_state_dict(path):
    # Checkpoints are plain state_dicts supplied by the project owner.
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        return torch.load(path, map_location="cpu")


def load_transformer(model_name: str):
    if model_name not in TRANSFORMERS:
        raise ValueError(f"Unsupported model: {model_name}")
    cfg = TRANSFORMERS[model_name]
    if not cfg["checkpoint"].is_file():
        raise FileNotFoundError(f"Checkpoint not found: {cfg['checkpoint']}")

    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForTokenClassification.from_pretrained(
        cfg["model_id"],
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id={v: k for k, v in ID2LABEL.items()},
    )
    state = _load_state_dict(cfg["checkpoint"])

    # Strict loading is deliberate: do not silently accept missing or unexpected
    # weights, which could otherwise make an apparently successful demo invalid.
    model.load_state_dict(state, strict=True)
    model.eval()
    return tokenizer, model


def predict_words(text: str, tokenizer: Any, model: Any, max_length: int = 512):
    words = text.split()
    if not words:
        return []

    encoded = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    with torch.inference_mode():
        logits = model(**encoded).logits[0]
        probs = torch.softmax(logits, dim=-1)
        pred_ids = probs.argmax(dim=-1).tolist()
        confidence = probs.max(dim=-1).values.tolist()

    word_ids = encoded.word_ids(batch_index=0)
    results, seen = [], set()
    for token_i, word_i in enumerate(word_ids):
        if word_i is None or word_i in seen or word_i >= len(words):
            continue
        seen.add(word_i)
        label_id = pred_ids[token_i]
        results.append({
            "word_index": word_i,
            "word": words[word_i],
            "label": ID2LABEL.get(label_id, "O"),
            "confidence": float(confidence[token_i]),
        })
    return results


def entities_from_predictions(predictions):
    entities = []
    i = 0
    while i < len(predictions):
        label = predictions[i]["label"]
        if not label.startswith("B-"):
            i += 1
            continue
        entity_type = label[2:]
        start = i
        end = i + 1
        while end < len(predictions) and predictions[end]["label"] == f"I-{entity_type}":
            end += 1
        chunk = predictions[start:end]
        entities.append({
            "text": " ".join(x["word"] for x in chunk),
            "type": entity_type,
            "start": chunk[0]["word_index"],
            "end": chunk[-1]["word_index"] + 1,
            "confidence": sum(x["confidence"] for x in chunk) / len(chunk),
        })
        i = end
    return entities


def render_highlighted_text(text: str, entities):
    words = text.split()
    by_start = {e["start"]: e for e in entities}
    out, i = [], 0
    while i < len(words):
        entity = by_start.get(i)
        if entity:
            end = min(entity["end"], len(words))
            label = entity["type"]
            css = "chemical" if label == "Chemical" else "disease"
            phrase = html.escape(" ".join(words[i:end]))
            out.append(
                f'<span class="entity {css}" title="{label}">'
                f'{phrase}<small>{label}</small></span>'
            )
            i = end
        else:
            out.append(html.escape(words[i]))
            i += 1
    return " ".join(out)
