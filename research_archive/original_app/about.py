"""
app/pages/about.py
------------------
Page 4 — About: project info, dataset, model descriptions, how to run.
"""

import streamlit as st
from components.model_loader import load_all_training_results, get_metric


def show():
    st.markdown('<div class="page-eyebrow">About</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">MedNER Lab</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-desc">Benchmarking sequence labeling models for biomedical '
        'Named Entity Recognition on BC5CDR.</div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns([3, 2], gap="large")

    with col_a:
        st.markdown("### Research Question")
        st.markdown("""
        > *To what extent can recent sequence labeling models grounded in deep learning
        > and fine-tuning of large pre-trained language models improve the automatic
        > recognition of named entities in specialised medical texts?*
        """)

        st.markdown("### Dataset — BC5CDR")
        st.markdown("""
        The **BioCreative V Chemical-Disease Relation** corpus is a gold-standard NER
        benchmark drawn from 1,500 PubMed abstracts. It annotates two entity types:

        | Entity | Example |
        |--------|---------|
        | **Chemical** | *acetaminophen, cisplatin, metformin* |
        | **Disease**  | *hepatotoxicity, epilepsy, hypertension* |

        Standard BIO annotation scheme. Official train / validation / test splits.
        """)

        st.markdown("### Models")

        models_info = [
            {
                "name": "BiLSTM-CRF",
                "type": "Classical Deep Learning",
                "desc": "Bidirectional LSTM with CRF decoding layer. "
                        "Trained from random embeddings on BC5CDR vocabulary. "
                        "Serves as the deep learning baseline (Huang et al., 2015).",
                "params": "~2M",
                "domain": "General",
                "color": "#64748B",
            },
            {
                "name": "BERT-base-cased",
                "type": "Transformer",
                "desc": "General-purpose transformer pre-trained on English Wikipedia "
                        "and BookCorpus. Fine-tuned for token classification on BC5CDR.",
                "params": "110M",
                "domain": "General",
                "color": "#3B82F6",
            },
            {
                "name": "BioBERT",
                "type": "Transformer · Domain-adapted",
                "desc": "BERT initialized from general pre-training, then continuously "
                        "pre-trained on PubMed abstracts and PMC full-text articles "
                        "(Lee et al., 2020).",
                "params": "110M",
                "domain": "Biomedical",
                "color": "#10B981",
            },
            {
                "name": "PubMedBERT",
                "type": "Transformer · From-scratch",
                "desc": "Pre-trained from scratch exclusively on PubMed abstracts. "
                        "No general-domain initialization — designed to avoid vocabulary "
                        "mismatch (Gu et al., 2021).",
                "params": "110M",
                "domain": "PubMed only",
                "color": "#8B5CF6",
            },
        ]

        for m in models_info:
            st.markdown(f"""
            <div class="model-card" style="border-left:3px solid {m['color']};">
                <div class="model-card-title" style="color:{m['color']};">{m['name']}</div>
                <div class="model-card-sub">{m['type']} · {m['params']} params · {m['domain']}</div>
                <div style="margin-top:0.5rem;font-size:0.85rem;color:#94A3B8;line-height:1.5;">
                    {m['desc']}
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_b:
        st.markdown("### Quick Results")
        results = load_all_training_results()
        if results:
            best_f1 = max(get_metric(r, "f1") for r in results.values())
            for mname, res in results.items():
                f1 = get_metric(res, "f1")
                p  = get_metric(res, "precision")
                r  = get_metric(res, "recall")
                star = " ★" if abs(f1 - best_f1) < 1e-6 else ""
                color = {
                    "BiLSTM-CRF": "#64748B",
                    "BERT":        "#3B82F6",
                    "BioBERT":     "#10B981",
                    "PubMedBERT":  "#8B5CF6",
                }.get(mname, "#94A3B8")
                score_cls = (
                    "score-high" if f1 >= 0.88 else
                    "score-medium" if f1 >= 0.80 else
                    "score-low"
                )
                st.markdown(f"""
                <div class="model-card" style="border-left:3px solid {color};">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span class="model-card-title" style="color:{color};">{mname}{star}</span>
                        <span class="score-pill {score_cls}">F1 {f1:.4f}</span>
                    </div>
                    <div style="margin-top:0.4rem;display:flex;gap:0.75rem;">
                        <span class="model-card-sub">P&nbsp;{p:.3f}</span>
                        <span class="model-card-sub">R&nbsp;{r:.3f}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Train models to see results here.")

        st.markdown("### How to Run")
        st.markdown("""
        ```bash
        # 1. Download BC5CDR
        python scripts/download_data.py

        # 2. Preprocess
        python scripts/preprocess.py

        # 3. Train BiLSTM-CRF
        python scripts/train_bilstm.py

        # 4. Fine-tune transformers
        python scripts/train_transformer.py --model biobert
        python scripts/train_transformer.py --model pubmedbert
        python scripts/train_transformer.py --model bert

        # 5. Evaluate + error analysis
        python scripts/evaluate.py --all --errors

        # 6. Launch this app
        streamlit run app/main.py
        ```
        """)

        st.markdown("### References")
        st.markdown("""
        <div style="font-size:0.82rem;color:#64748B;line-height:2;">
        Lee et al. (2020) — BioBERT<br>
        Gu et al. (2021) — PubMedBERT<br>
        Li et al. (2016) — BC5CDR dataset<br>
        Huang et al. (2015) — BiLSTM-CRF<br>
        Lafferty et al. (2001) — CRF
        </div>
        """, unsafe_allow_html=True)
show()
