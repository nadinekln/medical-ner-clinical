import json
from pathlib import Path

from .config import METRICS_DIR


METRIC_FILES = {
    "BiLSTM-CRF": "bilstm_crf_results.json",
    "BERT": "bert_results.json",
    "BioBERT": "biobert_results.json",
    "PubMedBERT": "pubmedbert_results.json",
}


def read_metrics():
    output = {}
    for model, filename in METRIC_FILES.items():
        path = METRICS_DIR / filename
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        test = data.get("test", data)
        report = test.get("report", {})
        # For transformer files, top-level metrics are micro averages.
        # The BiLSTM result file's top-level values are not the report's
        # micro-average; use report["micro avg"] consistently for comparisons.
        micro = report.get("micro avg", {})
        macro = report.get("macro avg", {})
        output[model] = {
            "precision": micro.get("precision", test.get("precision")),
            "recall": micro.get("recall", test.get("recall")),
            "f1": micro.get("f1-score", test.get("f1")),
            "macro_f1": macro.get("f1-score"),
            "chemical_f1": report.get("Chemical", {}).get("f1-score"),
            "disease_f1": report.get("Disease", {}).get("f1-score"),
            "chemical_support": report.get("Chemical", {}).get("support"),
            "disease_support": report.get("Disease", {}).get("support"),
            "raw": data,
        }
    return output
