"""
app/pages/demo.py
-----------------
Page 1 — Live Medical NER Demo
"""

import streamlit as st
import pandas as pd
import json

from components.model_loader import (
    load_transformer,
    load_bilstm,
    transformer_predict,
    bilstm_predict,
    extract_entity_spans,
    render_ner_html,
    MODEL_META,
    ENTITY_COLORS,
)


# ── Example texts ──────────────────────────────────────────────────────────────
EXAMPLES = {
    "Drug toxicity report": (
        "Acute acetaminophen overdose can cause severe hepatotoxicity and liver failure. "
        "Administration of N-acetylcysteine remains the primary antidote, while "
        "metformin is contraindicated in patients with renal impairment due to the "
        "risk of lactic acidosis."
    ),
    "Clinical trial abstract": (
        "Patients with type 2 diabetes mellitus were randomized to receive either "
        "sitagliptin 100 mg or placebo. The sitagliptin group showed significant "
        "reduction in HbA1c levels. Adverse events included nasopharyngitis and "
        "upper respiratory tract infection."
    ),
    "Adverse drug reaction": (
        "A 45-year-old patient developed Stevens-Johnson syndrome following treatment "
        "with carbamazepine for epilepsy. The patient also had a history of hypertension "
        "managed with amlodipine and chronic kidney disease."
    ),
    "Oncology report": (
        "The combination of cisplatin and paclitaxel was administered for non-small cell "
        "lung cancer. Grade 3 peripheral neuropathy and nephrotoxicity were observed. "
        "Dexamethasone was used as premedication to prevent hypersensitivity reactions."
    ),
}

AVAILABLE_MODELS = {
    "BioBERT":    "biobert",
    "PubMedBERT": "pubmedbert",
    "BERT":       "bert",
    "BiLSTM-CRF": "bilstm",
}

# ── FILE + OCR FUNCTIONS ──────────────────────────────────────────────────────
def extract_text_from_file(file):
    if file.type == "text/plain":
        return file.read().decode("utf-8")

    elif file.type == "application/pdf":
        import PyPDF2
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text

    return ""


def extract_text_from_image(file):
    import pytesseract
    from PIL import Image

    image = Image.open(file)
    text = pytesseract.image_to_string(image)
    return text


# ── MAIN PAGE ─────────────────────────────────────────────────────────────────
def show():

    # ── Page header ───────────────────────────────────────────────────────────
    st.markdown('<div class="page-eyebrow">Module 01</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Live NER Demo</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-desc">Paste clinical text and extract named entities in real time.</div>',
        unsafe_allow_html=True,
    )

    # ── Upload section (AJOUT PROPRE) ─────────────────────────────────────────
    st.markdown("### 📂 Upload (Optional)")

    uploaded_file = st.file_uploader(
        "Upload a file (txt, pdf)",
        type=["txt", "pdf"]
    )

    uploaded_image = st.file_uploader(
        "Upload an image (OCR)",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file:
        extracted_text = extract_text_from_file(uploaded_file)
        st.text_area("Extracted text (file)", extracted_text, height=150)
        st.session_state["demo_text"] = extracted_text

    if uploaded_image:
        extracted_text = extract_text_from_image(uploaded_image)
        st.image(uploaded_image, caption="Uploaded image")
        st.text_area("Extracted text (OCR)", extracted_text, height=150)
        st.session_state["demo_text"] = extracted_text

    # ── Layout ────────────────────────────────────────────────────────────────
    col_ctrl, col_out = st.columns([1, 2], gap="large")

    with col_ctrl:
        st.markdown("#### Model")

        selected_model = st.selectbox(
            "model",
            list(AVAILABLE_MODELS.keys()),
            label_visibility="collapsed",
        )

        meta = MODEL_META.get(selected_model, {})
        st.markdown(f"""
        <div class="model-card">
            <div class="model-card-title">{selected_model}</div>
            <div class="model-card-sub">
                {meta.get('type','—')} · {meta.get('domain','—')} · {meta.get('params','—')} params
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Settings")

        threshold = st.slider(
            "Confidence Threshold",
            0.0, 1.0, 0.70, 0.05
        )

        show_scores = st.toggle("Show confidence scores", value=False)

        st.markdown("#### Quick Examples")
        for label in EXAMPLES:
            if st.button(label, use_container_width=True):
                st.session_state["demo_text"] = EXAMPLES[label]

    with col_out:
        st.markdown("#### Input Text")
        if "demo_text" not in st.session_state:
            st.session_state["demo_text"] = list(EXAMPLES.values())[0]
        text = st.text_area(
                "text",
                value=st.session_state["demo_text"],
                height=160,
                label_visibility="collapsed",
            )

        
        run_btn = st.button("⚡ Analyze Text", use_container_width=True)

        spans = []  # important pour download bouton

        if run_btn and text.strip():
            model_key = AVAILABLE_MODELS[selected_model]

            with st.spinner(f"Running {selected_model}…"):
                if model_key == "bilstm":
                    model, vocab = load_bilstm()
                    predictions = bilstm_predict(text, model, vocab, threshold)
                else:
                    tokenizer, model = load_transformer(model_key)
                    predictions = transformer_predict(text, tokenizer, model, threshold)

            st.markdown("#### Annotated Text")
            html = render_ner_html(predictions, show_scores=show_scores)
            st.markdown(html, unsafe_allow_html=True)

            spans = extract_entity_spans(predictions)

        # ── DOWNLOAD JSON ─────────────────────────────────────────────────────
        if spans:
            json_data = json.dumps(spans, indent=2)

            st.download_button(
                label="⬇️ Download JSON",
                data=json_data,
                file_name="entities.json",
                mime="application/json"
            )
show()
