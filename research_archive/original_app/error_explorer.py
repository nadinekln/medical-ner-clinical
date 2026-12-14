"""
app/pages/error_explorer.py
----------------------------
Page 3 — Error Explorer Dashboard
  - Per-model error breakdown (TP/FN/FP)
  - Error type distribution
  - Top missed / spurious entities
  - Entity length vs detection rate
  - OOV analysis
  - Confusion matrix (from saved error JSON)
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np

from components.model_loader import (
    load_error_analysis,
    load_all_training_results,
    get_metric,
    MODEL_META,
)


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


def _tp_fn_fp_chart(analysis: dict, model_name: str):
    entity_types = ["Chemical", "Disease"]
    tp = [analysis["counts"]["tp"].get(e, 0) for e in entity_types]
    fn = [analysis["counts"]["fn"].get(e, 0) for e in entity_types]
    fp = [analysis["counts"]["fp"].get(e, 0) for e in entity_types]

    fig = go.Figure()
    for vals, name, color in [
        (tp, "TP", "#10B981"), (fn, "FN", "#EF4444"), (fp, "FP", "#F97316")
    ]:
        fig.add_trace(go.Bar(
            name=name, x=entity_types, y=vals,
            marker_color=color, marker_line_color="rgba(0,0,0,0)",
            text=vals, textposition="outside",
            textfont=dict(size=11, color="#CBD5E1"),
        ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="TP / FN / FP by Entity Type",
                   font=dict(size=13, color="#CBD5E1")),
        barmode="group", height=300,
    )
    fig.update_yaxes(title="Count")
    return fig


def _error_type_pie(analysis: dict):
    et     = analysis.get("error_types", {})
    labels = [k.replace("_", " ").title() for k, v in et.items() if v > 0]
    values = [v for v in et.values() if v > 0]
    colors = ["#EF4444", "#F97316", "#8B5CF6", "#3B82F6"][:len(labels)]

    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker=dict(colors=colors, line=dict(color="#0A0E1A", width=2)),
        textfont=dict(size=11),
        hole=0.45,
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Error Type Breakdown", font=dict(size=13, color="#CBD5E1")),
        height=300,
        showlegend=True,
    )
    fig.update_layout(legend=dict(orientation="v"))
    return fig


def _top_entities_chart(analysis: dict, key: str, title: str, color: str):
    items = analysis.get(key, [])[:12]
    if not items:
        return None

    # items can be list of [text, count] or list of dicts
    if isinstance(items[0], (list, tuple)):
        labels = [str(i[0]) for i in items]
        counts = [int(i[1]) for i in items]
    else:
        labels = [str(i.get("text", "")) for i in items]
        counts = [1] * len(items)

    fig = go.Figure(go.Bar(
        x=counts, y=labels, orientation="h",
        marker=dict(color=color, line_color="rgba(0,0,0,0)"),
        text=counts, textposition="outside",
        textfont=dict(size=10, color="#CBD5E1"),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=13, color="#CBD5E1")),
        height=max(280, len(labels) * 25 + 80),
        showlegend=False,
    )
    fig.update_xaxes(title="Count")
    fig.update_yaxes(autorange="reversed")
    return fig


def _length_detection_chart(all_analyses: dict):
    """Detection rate per entity length bucket — Chemical and Disease separate."""
    buckets = ["1", "2", "3", "4+"]
    fig = go.Figure()

    for etype, row_idx in [("Chemical", 0), ("Disease", 1)]:
        for mname, analysis in all_analyses.items():
            by_type = analysis.get("tp_lengths_by_type", {})
            fn_type = analysis.get("fn_lengths_by_type", {})

            tp_lens = by_type.get(etype, [])
            fn_lens = fn_type.get(etype, [])

            tp_b = {"1":0,"2":0,"3":0,"4+":0}
            fn_b = {"1":0,"2":0,"3":0,"4+":0}
            for l in tp_lens:
                tp_b[str(l) if l<=3 else "4+"] += 1
            for l in fn_lens:
                fn_b[str(l) if l<=3 else "4+"] += 1

            rates   = []
            x_valid = []
            for i, k in enumerate(buckets):
                total = tp_b[k] + fn_b[k]
                if total > 0:
                    rates.append(tp_b[k] / total)
                    x_valid.append(k)

            if rates:
                fig.add_trace(go.Scatter(
                    x=x_valid, y=rates,
                    name=f"{mname} ({etype})",
                    mode="lines+markers",
                    line=dict(
                        color=MODEL_COLORS.get(mname, "#94A3B8"),
                        dash="dash" if etype == "Disease" else "solid",
                        width=2,
                    ),
                    marker=dict(size=7),
                    legendgroup=mname,
                ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Detection Rate by Entity Length (solid=Chemical, dash=Disease)",
                   font=dict(size=13, color="#CBD5E1")),
        height=350,
    )
    fig.update_xaxes(title="Entity Length", categoryorder="array", categoryarray=buckets)
    fig.update_yaxes(title="Detection Rate", range=[0, 1.1])
    return fig


def _oov_bar(all_analyses: dict):
    model_list = list(all_analyses.keys())
    oov_counts = [
        len(a.get("oov_errors", []))
        for a in all_analyses.values()
    ]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="OOV Errors",
        x=model_list,
        y=oov_counts,
        marker_color="#EF4444"
    ))
    
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Total OOV Errors by Model",
                   font=dict(size=13, color="#CBD5E1")),
         height=300,
    )
    fig.update_yaxes(title="OOV Missed Entities")
    return fig


def show():
    st.markdown('<div class="page-eyebrow">Module 03</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Error Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-desc">Deep dive into model failure modes — '
        'missed entities, spurious predictions, OOV terms, and boundary errors.</div>',
        unsafe_allow_html=True,
    )

    all_analyses = load_error_analysis()
    all_results  = load_all_training_results()

    if not all_analyses:
        st.warning(
            "No error analysis files found in `results/metrics/`. "
            "Run `python scripts/evaluate.py --all --errors` first."
        )
        return

    # ── Model selector ─────────────────────────────────────────────────────────
    available = list(all_analyses.keys())
    model_name = st.selectbox(
        "Select model for detailed view",
        available,
        label_visibility="visible",
    )
    analysis = all_analyses[model_name]

    # ── Top-level error KPIs ───────────────────────────────────────────────────
    tp_total  = sum(analysis["counts"]["tp"].values())
    fn_total  = sum(analysis["counts"]["fn"].values())
    fp_total  = sum(analysis["counts"]["fp"].values())
    oov_count = analysis.get("oov_count", 0)
    err_types = analysis.get("error_types", {})

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("True Positives",  tp_total)
    k2.metric("False Negatives", fn_total)
    k3.metric("False Positives", fp_total)
    k4.metric("OOV Errors",      oov_count)
    k5.metric("Boundary Errors", err_types.get("boundary_error", 0))

    st.markdown("---")

    # ── Row 1: TP/FN/FP + Error type ─────────────────────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(_tp_fn_fp_chart(analysis, model_name), use_container_width=True)
    with c2:
        st.plotly_chart(_error_type_pie(analysis), use_container_width=True)

    # ── Row 2: Top missed / spurious ─────────────────────────────────────────
    c3, c4 = st.columns(2)
    with c3:
        fig_missed = _top_entities_chart(
            analysis, "top_missed",
            "Most Missed Entities (FN)", "#EF4444"
        )
        if fig_missed:
            st.plotly_chart(fig_missed, use_container_width=True)
    with c4:
        fig_spur = _top_entities_chart(
            analysis, "top_spurious",
            "Most Spurious Predictions (FP)", "#F97316"
        )
        if fig_spur:
            st.plotly_chart(fig_spur, use_container_width=True)

    st.markdown("---")
    st.markdown("### Cross-Model Analysis")

    # ── Length vs detection rate ──────────────────────────────────────────────
    st.plotly_chart(_length_detection_chart(all_analyses), use_container_width=True)

    # ── OOV bar ───────────────────────────────────────────────────────────────
    c5, c6 = st.columns(2)
    with c5:
        st.plotly_chart(_oov_bar(all_analyses), use_container_width=True)

    with c6:
        # Top OOV terms across all models
        from collections import Counter
        oov_counter = Counter()
        for a in all_analyses.values():
            for e in a.get("oov_errors", []):
                oov_counter[e] += 1
                
                

        top_oov = oov_counter.most_common(15)
        if top_oov:
            terms, counts = zip(*top_oov)
            fig_oov = go.Figure(go.Bar(
                x=list(counts), y=list(terms), orientation="h",
                marker=dict(color="#8B5CF6", line_color="rgba(0,0,0,0)"),
                text=list(counts), textposition="outside",
                textfont=dict(size=10, color="#CBD5E1"),
            ))
            fig_oov.update_layout(
                **PLOTLY_LAYOUT,
                title=dict(text="Most Missed OOV Terms (all models)",
                           font=dict(size=13, color="#CBD5E1")),
                height=400,
                showlegend=False,
            )
            fig_oov.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_oov, use_container_width=True)

    st.markdown("---")

    # ── Raw error examples table ───────────────────────────────────────────────
    with st.expander("🔍 Raw Error Examples", expanded=False):
        raw = analysis.get("raw_errors", {})
        err_type_sel = st.selectbox(
            "Error type", list(raw.keys()), label_visibility="visible"
        )
        examples = raw.get(err_type_sel, [])
        if examples:
            df = pd.DataFrame(examples)
            # Clean up columns for display
            display_cols = [c for c in ["text","type","true_type","pred_type","length","is_oov","sent"]
                            if c in df.columns]
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True)
        else:
            st.info("No examples for this error type.")
show()
