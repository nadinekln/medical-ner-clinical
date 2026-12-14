
import argparse
import json
import pathlib
from typing import Optional, Tuple, List, Dict

import numpy as np
import torch
import matplotlib.pyplot as plt

from datasets import load_from_disk
from loguru import logger
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer
from tqdm import tqdm

ROOT          = pathlib.Path(__file__).parent
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR   = ROOT / "results" / "metrics"
MODEL_DIR     = ROOT / "models"
DATASET_DIR   = ROOT / "bc5cdr_dataset"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {
    0: "O",
    1: "B-Chemical",
    2: "I-Chemical",
    3: "B-Disease",
    4: "I-Disease",
}

IGNORE_INDEX = -100

MODEL_REGISTRY = {
    "bert":       "bert-base-cased",
    "biobert":    "dmis-lab/biobert-base-cased-v1.2",
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
}

plt.style.use("seaborn-v0_8-whitegrid")


def extract_entities(tokens, labels):
    entities = []
    i = 0

    while i < len(labels):
        label = labels[i]

        if label.startswith("B-"):
            etype = label[2:]
            start = i
            j = i + 1

            while j < len(labels) and labels[j] == f"I-{etype}":
                j += 1

            words = []
            for tok in tokens[start:j]:
                if tok.startswith("##"):
                    words[-1] += tok[2:]
                else:
                    words.append(tok)
            text = " ".join(words)

            entities.append({
                "text": text,
                "type": etype,
                "start": start,
                "end": j,
                "length": j - start
            })

            i = j
        else:
            i += 1

    return entities


def analyse_errors(tokens_list, true_labels, pred_labels, tokenizer_vocab):
    analysis = {
        "counts": {"tp": {}, "fn": {}, "fp": {}},
        "error_types": {
            "missed_entity": 0,
            "spurious_entity": 0,
        },
        "oov_errors": [],
    }

    for tokens, true_seq, pred_seq in zip(tokens_list, true_labels, pred_labels):

        true_entities = extract_entities(tokens, true_seq)
        pred_entities = extract_entities(tokens, pred_seq)

        true_set = {(e["start"], e["end"], e["type"]): e for e in true_entities}
        pred_set = {(e["start"], e["end"], e["type"]): e for e in pred_entities}

        for key, ent in true_set.items():
            etype = ent["type"]

            if key in pred_set:
                analysis["counts"]["tp"][etype] = analysis["counts"]["tp"].get(etype, 0) + 1
            else:
                analysis["counts"]["fn"][etype] = analysis["counts"]["fn"].get(etype, 0) + 1
                analysis["error_types"]["missed_entity"] += 1

                text = ent["text"]
                if (
                    text.startswith("##") or
                    "[CLS]" in text or
                    "[SEP]" in text or
                    not any(c.isalpha() for c in text)
                ):
                    continue
                clean_tokens = [t.replace("##", "") for t in text.split()]
                is_oov = all(t.lower() not in tokenizer_vocab for t in clean_tokens)
                if is_oov:
                    analysis["oov_errors"].append(text)
                
        for key, ent in pred_set.items():
            etype = ent["type"]
            if key not in true_set:
                analysis["counts"]["fp"][etype] = analysis["counts"]["fp"].get(etype, 0) + 1
                analysis["error_types"]["spurious_entity"] += 1

    return analysis


def get_transformer_predictions(model_key: str):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_path = MODEL_DIR / "transformers" / f"{model_key}_best.pt"
    

    if not model_path.exists():
        print(f"[SKIP] Missing model: {model_path}")
        return [], [], [], {}

    base_models = {
        "bert": "bert-base-cased",
        "biobert": "dmis-lab/biobert-base-cased-v1.2",
        "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    }

    tokenizer = AutoTokenizer.from_pretrained(base_models[model_key])
    tokenizer_vocab = tokenizer.get_vocab()

    model = AutoModelForTokenClassification.from_pretrained(
        base_models[model_key],
        num_labels=5
    )

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    raw_dataset = load_from_disk(str(DATASET_DIR / "test"))

    test_ds = load_from_disk(str(PROCESSED_DIR / f"{model_key}_test"))
    test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    loader = DataLoader(test_ds, batch_size=16)

    all_true, all_pred = [], []

    with torch.no_grad():
        for batch in tqdm(loader):

            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )

            preds = torch.argmax(outputs.logits, dim=-1)

            for p_row, l_row in zip(preds, batch["labels"]):

                true_seq, pred_seq = [], []

                for p, l in zip(p_row.tolist(), l_row.tolist()):
                    if l == IGNORE_INDEX:
                        continue

                    true_seq.append(LABEL_MAP[l])
                    pred_seq.append(LABEL_MAP.get(p, "O"))

                all_true.append(true_seq)
                all_pred.append(pred_seq)

    tokens_list = []
    for example in test_ds:
        tokens = tokenizer.convert_ids_to_tokens(example["input_ids"])
        labels = example["labels"]
        filtered_tokens = [
            t for t, l in zip(tokens, labels) if l != IGNORE_INDEX
        ]
        tokens_list.append(filtered_tokens)


    print(f"[INFO] {model_key}: {len(tokens_list)} samples")

    return tokens_list, all_true, all_pred, tokenizer_vocab

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--errors", action="store_true")
    args = parser.parse_args()

    if args.errors:

        for m in MODEL_REGISTRY:

            print(f"\nRunning error analysis for {m}...")

            tokens, true, pred, tokenizer_vocab = get_transformer_predictions(m)

            if len(tokens) == 0:
                print(f"[SKIP] No tokens for {m}")
                continue

            analysis = analyse_errors(tokens, true, pred, tokenizer_vocab)

            out = RESULTS_DIR / f"error_analysis_{m}.json"

            with open(out, "w") as f:
                json.dump(analysis, f, indent=2)

            print(f"Saved → {out}")

    print("\nDONE")


if __name__ == "__main__":
    main()
    print("ROOT =", ROOT)
    print("RESULTS_DIR =", RESULTS_DIR)

