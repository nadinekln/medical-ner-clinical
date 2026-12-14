from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd

from src.config import TRANSFORMERS, CLINICALBERT
from src.inference import load_transformer, predict_words, entities_from_predictions, render_highlighted_text
from src.metrics import read_metrics

st.set_page_config(page_title="MedNER Lab", page_icon="🧬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
:root { color-scheme: dark; }
.stApp { background: #090f1c; color: #e5edf7; }
[data-testid="stSidebar"] { background: #0d1727; border-right: 1px solid #223149; }
.block-container { max-width: 1320px; padding-top: 2rem; }
h1,h2,h3 { letter-spacing: -0.025em; }
h1 { font-weight: 800; }
[data-testid="stMetric"] { background:#101d30; border:1px solid #263951; padding:1rem; border-radius:14px; }
[data-testid="stMetricValue"] { font-family:'JetBrains Mono',monospace; color:#67d3f5; }
.stButton>button { border-radius:9px; border:1px solid #287ba3; background:#12324b; color:#e7f8ff; }
.entity { border-radius:6px; padding:3px 5px; margin:1px; display:inline-block; font-weight:600; }
.entity small { display:block; font-size:.65rem; letter-spacing:.06em; text-transform:uppercase; opacity:.85; }
.chemical { background:#123d56; border:1px solid #277da6; color:#8ee1ff; }
.disease { background:#4a202c; border:1px solid #a4495c; color:#ffb3c0; }
.output { background:#101d30; border:1px solid #263951; padding:1.2rem; border-radius:12px; line-height:2.2; }
.muted { color:#9aaec5; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧬 MedNER Lab")
    st.caption("CLINICAL & BIOMEDICAL NAMED ENTITY RECOGNITION")
    page = st.radio("Workspace", ["Overview", "Live NER demo", "Model benchmark", "Research notes"])
    st.divider()
    st.caption("Dataset: BC5CDR")
    st.caption("Labels: Chemical · Disease")

metrics = read_metrics()

if page == "Overview":
    st.title("Medical Named Entity Recognition")
    st.markdown('<p class="muted">A reproducible research workspace for comparing sequence-labeling models on biomedical abstracts.</p>', unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].metric("Reported models", "4")
    cols[1].metric("Fine-tuned checkpoints", "3")
    cols[2].metric("Entity classes", "2")
    cols[3].metric("Dataset", "BC5CDR")
    st.subheader("Reported benchmark results")
    if metrics:
        rows = []
        for name, m in metrics.items():
            rows.append({
                "Model": name,
                "Micro precision": m["precision"],
                "Micro recall": m["recall"],
                "Micro F1": m["f1"],
                "Macro F1": m["macro_f1"],
                "Chemical F1": m["chemical_f1"],
                "Disease F1": m["disease_f1"],
                "Chemical support": m["chemical_support"],
                "Disease support": m["disease_support"],
            })
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({
            c: "{:.3f}" for c in ["Micro precision","Micro recall","Micro F1","Macro F1","Chemical F1","Disease F1"]
        }), use_container_width=True, hide_index=True)
        st.warning(
            "These are imported historical result files, not a newly rerun benchmark. "
            "The reported entity supports differ between models, so the figures should "
            "not be treated as a controlled head-to-head comparison until all models "
            "are evaluated on the same examples with the same entity-level scoring."
        )
    else:
        st.info("No metrics JSON files found in results/metrics.")
    st.subheader("Model availability")
    status = [
        ("BiLSTM-CRF", "Checkpoint included; vocabulary and exact inference implementation are missing."),
        ("BERT", "Fine-tuned checkpoint included; live inference available."),
        ("BioBERT", "Fine-tuned checkpoint included; live inference available."),
        ("ClinicalBERT", "Planned fifth model; no fine-tuned checkpoint or result file was supplied."),
        ("PubMedBERT", "Fine-tuned checkpoint included; live inference available."),
    ]
    for model, detail in status:
        st.markdown(f"**{model}** — {detail}")

elif page == "Live NER demo":
    st.title("Live biomedical NER")
    st.markdown('<p class="muted">Run one of the supplied fine-tuned transformer checkpoints on text you provide.</p>', unsafe_allow_html=True)
    model_name = st.selectbox("Model", list(TRANSFORMERS.keys()), index=1)
    sample = ("Acute acetaminophen overdose can cause hepatotoxicity. "
              "Metformin may be associated with lactic acidosis in susceptible patients.")
    text = st.text_area("Biomedical text", value=sample, height=150)
    threshold = st.slider("Minimum entity confidence shown", 0.0, 1.0, 0.0, 0.05)
    if st.button("Run named entity recognition", type="primary"):
        if not text.strip():
            st.warning("Enter text before running inference.")
        else:
            try:
                with st.spinner(f"Loading {model_name} and running inference..."):
                    tokenizer, model = load_transformer(model_name)
                    predictions = predict_words(text, tokenizer, model)
                    entities = entities_from_predictions(predictions)
                visible = [e for e in entities if e["confidence"] >= threshold]
                st.subheader("Annotated text")
                st.markdown(
                    f'<div class="output">{render_highlighted_text(text, visible)}</div>',
                    unsafe_allow_html=True,
                )
                if visible:
                    st.dataframe(pd.DataFrame(visible), use_container_width=True, hide_index=True)
                else:
                    st.info("No Chemical or Disease entities passed the selected threshold.")
                st.caption("Predictions are research outputs, not clinical advice or validated clinical decision support.")
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
                st.info("Check that the checkpoint, model identifier, and installed Transformers version are compatible.")

elif page == "Model benchmark":
    st.title("Model benchmark")
    if not metrics:
        st.info("No benchmark results available.")
    else:
        df = pd.DataFrame([
            {"Model": name, "Precision": m["precision"], "Recall": m["recall"], "Micro F1": m["f1"]}
            for name, m in metrics.items()
        ]).set_index("Model")
        st.bar_chart(df[["Precision","Recall","Micro F1"]], y_label="Score")
        st.dataframe(df.style.format("{:.4f}"), use_container_width=True)
        st.caption("Micro averages are read from each report's `micro avg` row where available.")
        st.subheader("Entity-level F1")
        entity_df = pd.DataFrame([
            {"Model": name, "Chemical": m["chemical_f1"], "Disease": m["disease_f1"]}
            for name, m in metrics.items()
        ]).set_index("Model")
        st.bar_chart(entity_df, y_label="F1")
        st.warning("Different support counts appear in the supplied reports. Investigate token alignment, truncation, split identity, and scoring before claiming a definitive ranking.")

else:
    st.title("Research notes & reproducibility")
    st.markdown("""
### Research question
To what extent can sequence-labeling models based on recurrent networks and pretrained language models improve automatic recognition of named entities in specialised biomedical text?

### Dataset and task
The supplied project identifies BC5CDR and a five-tag BIO label space:
`O`, `B-Chemical`, `I-Chemical`, `B-Disease`, `I-Disease`.

### Five-model research plan
1. BiLSTM-CRF — classical deep-learning baseline.
2. BERT — general-domain transformer.
3. BioBERT — biomedical-domain transformer.
4. ClinicalBERT — planned fifth model; not fine-tuned in the supplied artifacts.
5. PubMedBERT — PubMed-domain transformer.

### Known artifact gaps
- No BC5CDR dataset or processed split directories were supplied.
- The BiLSTM checkpoint is present, but its vocabulary and the model implementation/config needed for faithful inference are absent.
- ClinicalBERT has no fine-tuned checkpoint or metrics.
- The three transformer checkpoints are included and strict state-dictionary loading is used.
- Original notebooks and app files are preserved under `research_archive/`; they are reference material, not guaranteed end-to-end runnable scripts.
- Existing metric JSON files have not been regenerated in this package.

### Important evaluation caveat
The supplied reports show different entity supports across models. This is a warning sign that the runs may not have been scored over identical effective examples. Compare all systems using one fixed test split, consistent word/subword alignment, identical entity-level span scoring, and explicit micro/macro definitions.

### Research-only disclaimer
This application is an educational/research prototype. It is not a medical device, does not provide diagnosis, and must not be used to guide patient care.
""")
