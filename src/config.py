from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "results" / "metrics"

LABEL2ID = {
    "O": 0,
    "B-Chemical": 1,
    "I-Chemical": 2,
    "B-Disease": 3,
    "I-Disease": 4,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
NUM_LABELS = len(LABEL2ID)

# These identifiers match the checkpoint architecture/vocabulary families used
# by the supplied training artifacts.
TRANSFORMERS = {
    "BERT": {
        "key": "bert",
        "model_id": "bert-base-cased",
        "checkpoint": MODEL_DIR / "transformers" / "bert_best.pt",
        "description": "General-domain BERT fine-tuned for BC5CDR token classification.",
    },
    "BioBERT": {
        "key": "biobert",
        "model_id": "dmis-lab/biobert-base-cased-v1.2",
        "checkpoint": MODEL_DIR / "transformers" / "biobert_best.pt",
        "description": "Biomedical-domain BERT fine-tuned for BC5CDR token classification.",
    },
    "PubMedBERT": {
        "key": "pubmedbert",
        "model_id": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "checkpoint": MODEL_DIR / "transformers" / "pubmedbert_best.pt",
        "description": "PubMed-pretrained model fine-tuned for BC5CDR token classification.",
    },
}

# ClinicalBERT is retained as the fifth research model in the project plan.
# No fine-tuned ClinicalBERT checkpoint or ClinicalBERT test metrics were supplied.
CLINICALBERT = {
    "model_id": "emilyalsentzer/Bio_ClinicalBERT",
    "status": "not_fine_tuned",
}
