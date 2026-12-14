"""
app/pages/comparison.py
------------------------
Page 2 — Model Comparison Mode
  - Same text → all models side by side
  - Training metrics comparison (P/R/F1 per entity)
  - Training curves overlay
  - Per-model entity table
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from components.model_loader import (
    load_transformer,
    load_bilstm,
    transformer_predict,
    bilstm_predict,
    extract_entity_spans,
    render_ner_html,
    load_all_training_results,
    get_metric,
    MODEL_META,
    ENTITY_COLORS,
)


AVAILABLE_MODELS = {
    "BiLSTM-CRF": "bilstm",
    "BERT":        "bert",
    "BioBERT":     "biobert",
    "PubMedBERT":  "pubmedbert",
}

MODEL_COLORS = {
    "BiLSTM-CRF": "#64748B",
    "BERT":        "#3B82F6",
    "BioBERT":     "#10B981",
    "PubMedBERT":  "#8B5CF6",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#94A3B8", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(
        bgcolor="rgba(13,17,23,0.8)",
        bordercolor="#1E2736",
        borderwidth=1,
        font=dict(color="#CBD5E1", size=11),
    ),
    xaxis=dict(gridcolor="#1E2736", zerolinecolor="#1E2736"),
    yaxis=dict(gridcolor="#1E2736", zerolinecolor="#1E2736"),
)

EXAMPLE_TEXT = (
    "Acute acetaminophen overdose can cause severe hepatotoxicity and liver failure. "
    "Administration of N-acetylcysteine remains the primary antidote, while "
    "metformin is contraindicated in patients with renal impairment due to the "
)


def _run_model(model_name: str, model_key: str, text: str, threshold: float):
    """Run inference for one model, return (predictions, spans, error_msg)."""
    try:
        if model_key == "bilstm":
            model, vocab = load_bilstm()
            if model is None:
                return None, None, "Checkpoint not found"
            preds = bilstm_predict(text, model, vocab, threshold)
        else:
            tok, model = load_transformer(model_key)
            if model is None:
                return None, None, "Checkpoint not found"
            preds = transformer_predict(text, tok, model, threshold)
        spans = extract_entity_spans(preds)
        return preds, spans, None
    except Exception as e:
        return None, None, str(e)


def _metrics_bar_chart(all_results: dict, metric_key: str, title: str):
    """Plotly grouped bar: all models, Chemical + Disease side by side."""
    model_names = list(all_results.keys())
    chem_vals   = [get_metric(all_results[m], metric_key, "Chemical") for m in model_names]
    dis_vals    = [get_metric(all_results[m], metric_key, "Disease")  for m in model_names]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Chemical", x=model_names, y=chem_vals,
        marker_color="#3B82F6", marker_line_color="rgba(0,0,0,0)",
        text=[f"{v:.3f}" for v in chem_vals],
        textposition="outside", textfont=dict(size=10, color="#93C5FD"),
    ))
    fig.add_trace(go.Bar(
        name="Disease",  x=model_names, y=dis_vals,
        marker_color="#EF4444", marker_line_color="rgba(0,0,0,0)",
        text=[f"{v:.3f}" for v in dis_vals],
        textposition="outside", textfont=dict(size=10, color="#FCA5A5"),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=14, color="#CBD5E1")),
        barmode="group",
        height=300,
    )
    fig.update_yaxes(range=[0, 1.15])
    return fig


def _training_curves(all_results: dict):
    """Plotly line chart: val F1 training curves for all models."""
    fig = go.Figure()
    for mname, res in all_results.items():
        hist = res.get("history", [])
        if not hist:
            continue
        fig.add_trace(go.Scatter(
            x=[h["epoch"] for h in hist],
            y=[h["val_f1"]  for h in hist],
            name=mname,
            mode="lines+markers",
            line=dict(color=MODEL_COLORS.get(mname, "#94A3B8"), width=2.5),
            marker=dict(size=5),
        ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Validation F1 — Training Curves", font=dict(size=14, color="#CBD5E1")),
        height=320,
    )
    fig.update_xaxes(range=[0, 1.12], title="F1-Score")
    fig.update_yaxes(title="")
    return fig


def _overall_f1_chart(all_results: dict):
    """Plotly horizontal bar: overall test F1."""
    model_names = list(all_results.keys())
    f1s         = [get_metric(all_results[m], "f1") for m in model_names]
    sorted_data = sorted(zip(model_names, f1s), key=lambda x: x[1])
    names, vals = zip(*sorted_data)

    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker=dict(
            color=[MODEL_COLORS.get(n, "#94A3B8") for n in names],
            line_color="rgba(0,0,0,0)",
        ),
        text=[f"{v:.4f}" for v in vals],
        textposition="outside",
        textfont=dict(size=11, color="#CBD5E1"),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Overall F1-Score (Test Set)", font=dict(size=14, color="#CBD5E1")),
        height=280,
        showlegend=False,
    )
    fig.update_xaxes(range=[0, 1.12], title="F1-Score")
    fig.update_yaxes(title="")
    return fig


def show():
    st.markdown('<div class="page-eyebrow">Module 02</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Model Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-desc">Same text, all models — side by side entity extraction '
        'and benchmark metrics.</div>',
        unsafe_allow_html=True,
    )

    tab_live, tab_metrics = st.tabs(["⚡  Live Comparison", "📊  Benchmark Metrics"])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — LIVE SIDE BY SIDE
    # ══════════════════════════════════════════════════════════════════════════
    with tab_live:
        st.markdown("#### Input Text")

        ctrl_a, ctrl_b = st.columns([3, 1])
        with ctrl_a:
            text = st.text_area(
                "text",
                value=EXAMPLE_TEXT,
                height=130,
                label_visibility="collapsed",
            )
        with ctrl_b:
            st.markdown("**Models to compare**")
            selected = {
                m: st.checkbox(m, value=(m in ["BioBERT", "PubMedBERT"]))
                for m in AVAILABLE_MODELS
            }
            threshold = st.slider("Threshold", 0.0, 1.0, 0.70, 0.05,
                                  help="Confidence threshold for ⚠ flag")

        run_btn = st.button("⚡  Compare Models", use_container_width=True)

        if run_btn and text.strip():
            models_to_run = {k: v for k, v in AVAILABLE_MODELS.items() if selected.get(k)}
            if not models_to_run:
                st.warning("Select at least one model.")
                return

            cols = st.columns(len(models_to_run))
            all_spans_data = []

            for col, (mname, mkey) in zip(cols, models_to_run.items()):
                with col:
                    color = MODEL_COLORS.get(mname, "#94A3B8")
                    st.markdown(
                        f'<div style="font-family:\'Syne\',sans-serif;font-weight:700;'
                        f'font-size:1rem;color:{color};margin-bottom:0.5rem;'
                        f'border-bottom:2px solid {color};padding-bottom:4px;">'
                        f'{mname}</div>',
                        unsafe_allow_html=True,
                    )
                    with st.spinner(f"Running {mname}…"):
                        preds, spans, err = _run_model(mname, mkey, text, threshold)

                    if err:
                        st.error(f"Not available: {err}")
                        continue

                    # Annotated text
                    html = render_ner_html(preds, show_scores=False)
                    st.markdown(html, unsafe_allow_html=True)

                    # Mini entity summary
                    chem_n = sum(1 for s in spans if s["type"] == "Chemical")
                    dis_n  = sum(1 for s in spans if s["type"] == "Disease")
                    unc_n  = sum(1 for s in spans if s["is_uncertain"])

                    st.markdown(
                        f'<div style="margin-top:0.75rem;display:flex;gap:0.5rem;flex-wrap:wrap;">'
                        f'<span class="score-pill score-high">⚗ {chem_n} chem</span>'
                        f'<span class="score-pill score-low">🩺 {dis_n} dis</span>'
                        + (f'<span class="score-pill score-medium">⚠ {unc_n}</span>' if unc_n else "")
                        + f'</div>',
                        unsafe_allow_html=True,
                    )

                    all_spans_data.append({
                        "model": mname, "chemicals": chem_n,
                        "diseases": dis_n, "total": chem_n + dis_n,
                    })

            # Cross-model summary table
            if all_spans_data:
                st.markdown("---")
                st.markdown("#### Entity Count Comparison")
                df = pd.DataFrame(all_spans_data).set_index("model")
                st.dataframe(df, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — BENCHMARK METRICS
    # ══════════════════════════════════════════════════════════════════════════
    with tab_metrics:
        all_results = load_all_training_results()

        if not all_results:
            st.warning(
                "No training results found. Train models first and make sure "
                "`results/metrics/` contains the JSON files.",
            )
            return

        # ── Summary table ──────────────────────────────────────────────────────
        st.markdown("#### Results Summary")
        rows = []
        best_f1 = max(get_metric(r, "f1") for r in all_results.values())
        for mname, res in all_results.items():
            f1   = get_metric(res, "f1")
            rows.append({
                "Model":      mname,
                "Precision":  f"{get_metric(res, 'precision'):.4f}",
                "Recall":     f"{get_metric(res, 'recall'):.4f}",
                "F1":         f"{f1:.4f}",
                "Chem F1":    f"{get_metric(res, 'f1', 'Chemical'):.4f}",
                "Disease F1": f"{get_metric(res, 'f1', 'Disease'):.4f}",
                "Best":       "★" if abs(f1 - best_f1) < 1e-6 else "",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # ── Top-level metrics ────────────────────────────────────────────────
        m_cols = st.columns(len(all_results))
        for col, (mname, res) in zip(m_cols, all_results.items()):
            f1   = get_metric(res, "f1")
            col.metric(mname, f"{f1:.4f}", delta=None)

        st.markdown("---")

        # ── Charts ────────────────────────────────────────────────────────────
        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(_overall_f1_chart(all_results), use_container_width=True)
        with ch2:
            st.plotly_chart(_training_curves(all_results), use_container_width=True)

        st.markdown("---")

        ch3, ch4, ch5 = st.columns(3)
        with ch3:
            st.plotly_chart(
                _metrics_bar_chart(all_results, "f1", "F1-Score by Entity Type"),
                use_container_width=True,
            )
        with ch4:
            st.plotly_chart(
                _metrics_bar_chart(all_results, "precision", "Precision by Entity Type"),
                use_container_width=True,
            )
        with ch5:
            st.plotly_chart(
                _metrics_bar_chart(all_results, "recall", "Recall by Entity Type"),
                use_container_width=True,
            )
show()
