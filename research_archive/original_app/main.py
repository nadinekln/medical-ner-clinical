"""
app/main.py
-----------
Medical NER — Streamlit App entry point.

Run with:
    streamlit run app/main.py
"""

import streamlit as st

st.set_page_config(
    page_title="MedNER Lab",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS — dark clinical aesthetic ──────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0A0E1A;
    color: #E2E8F0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0D1117;
    border-right: 1px solid #1E2736;
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'Syne', sans-serif;
    color: #38BDF8;
}

/* ── Main container ── */
.main .block-container {
    padding: 2rem 3rem;
    max-width: 1400px;
}

/* ── Headers ── */
h1 { font-family: 'Syne', sans-serif !important; font-weight: 800 !important;
     color: #F0F6FF !important; letter-spacing: -0.03em; }
h2 { font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
     color: #CBD5E1 !important; }
h3 { font-family: 'Syne', sans-serif !important; font-weight: 600 !important;
     color: #94A3B8 !important; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1E2736;
    border-radius: 12px;
    padding: 1rem 1.25rem;
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.8rem !important;
    color: #38BDF8 !important;
}
[data-testid="stMetricLabel"] {
    font-family: 'Syne', sans-serif !important;
    color: #64748B !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #0EA5E9, #6366F1);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    transition: all 0.2s ease;
    box-shadow: 0 0 20px rgba(14,165,233,0.3);
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 0 30px rgba(14,165,233,0.5);
}

/* ── Text area ── */
.stTextArea textarea {
    background: #111827 !important;
    border: 1px solid #1E2736 !important;
    border-radius: 10px !important;
    color: #E2E8F0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
}
.stTextArea textarea:focus {
    border-color: #38BDF8 !important;
    box-shadow: 0 0 0 2px rgba(56,189,248,0.15) !important;
}

/* ── Selectbox / Slider ── */
.stSelectbox > div > div,
.stMultiSelect > div > div {
    background: #111827 !important;
    border: 1px solid #1E2736 !important;
    border-radius: 8px !important;
    color: #E2E8F0 !important;
}
.stSlider > div > div > div { background: #38BDF8 !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #0D1117;
    border-radius: 10px;
    padding: 0.25rem;
    gap: 0.25rem;
    border: 1px solid #1E2736;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: #64748B;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    padding: 0.4rem 1.2rem;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #0EA5E9, #6366F1) !important;
    color: white !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1E2736;
    border-radius: 10px;
    overflow: hidden;
}

/* ── Divider ── */
hr { border-color: #1E2736 !important; }

/* ── Radio ── */
.stRadio > div { gap: 0.5rem; }
.stRadio label {
    background: #111827;
    border: 1px solid #1E2736;
    border-radius: 8px;
    padding: 0.4rem 1rem;
    color: #94A3B8;
    font-family: 'Syne', sans-serif;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.2s;
}
.stRadio label:hover { border-color: #38BDF8; color: #E2E8F0; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #111827;
    border: 1px solid #1E2736;
    border-radius: 10px;
}

/* ── Info / Warning boxes ── */
.stAlert {
    border-radius: 10px;
    border-left: 3px solid #38BDF8;
    background: #0D1117;
}

/* ── Entity badge base ── */
.entity-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 5px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    margin-left: 4px;
    vertical-align: middle;
    letter-spacing: 0.04em;
}
.entity-chemical {
    background: rgba(14,165,233,0.18);
    color: #38BDF8;
    border: 1px solid rgba(14,165,233,0.4);
}
.entity-disease {
    background: rgba(239,68,68,0.18);
    color: #F87171;
    border: 1px solid rgba(239,68,68,0.4);
}
.entity-uncertain {
    background: rgba(251,191,36,0.18);
    color: #FCD34D;
    border: 1px solid rgba(251,191,36,0.4);
}

/* ── NER output container ── */
.ner-output {
    background: #111827;
    border: 1px solid #1E2736;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    line-height: 2.2;
    font-family: 'Inter', sans-serif;
    font-size: 1rem;
    color: #CBD5E1;
}
.ner-entity-wrap {
    display: inline-block;
    background: rgba(56,189,248,0.08);
    border-radius: 6px;
    padding: 1px 3px;
    margin: 0 1px;
}

/* ── Model card ── */
.model-card {
    background: #111827;
    border: 1px solid #1E2736;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
    transition: border-color 0.2s;
}
.model-card:hover { border-color: #38BDF8; }
.model-card-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    color: #F0F6FF;
}
.model-card-sub {
    font-size: 0.8rem;
    color: #64748B;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Score pill ── */
.score-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    font-weight: 600;
}
.score-high   { background: rgba(16,185,129,0.2); color: #34D399; border: 1px solid rgba(16,185,129,0.4); }
.score-medium { background: rgba(251,191,36,0.2); color: #FCD34D; border: 1px solid rgba(251,191,36,0.4); }
.score-low    { background: rgba(239,68,68,0.2);  color: #F87171; border: 1px solid rgba(239,68,68,0.4); }

/* ── Sidebar logo / branding ── */
.sidebar-brand {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.4rem;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #38BDF8, #818CF8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.25rem;
}
.sidebar-sub {
    font-size: 0.72rem;
    color: #475569;
    font-family: 'JetBrains Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 1.5rem;
}

/* ── Page title accent ── */
.page-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: #38BDF8;
    margin-bottom: 0.25rem;
}
.page-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.2rem;
    letter-spacing: -0.03em;
    color: #F0F6FF;
    margin-bottom: 0.1rem;
    line-height: 1.1;
}
.page-desc {
    color: #64748B;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar navigation ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🧬 MedNER Lab</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">BC5CDR · NER Benchmark</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Navigate")

    page = st.radio(
        "page",
        ["🔬  Live NER Demo",
         "⚖️  Model Comparison",
         "📊  Error Explorer",
         "ℹ️  About"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#334155; font-family:"JetBrains Mono",monospace;
                line-height:1.8;'>
    Dataset&nbsp;&nbsp; BC5CDR<br>
    Entities&nbsp; Chemical · Disease<br>
    Models&nbsp;&nbsp;&nbsp; BiLSTM-CRF<br>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; BERT-base<br>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; BioBERT<br>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; PubMedBERT
    </div>
    """, unsafe_allow_html=True)

# ── Route pages ───────────────────────────────────────────────────────────────
if "Demo" in page:
    from pages.demo import show
    show()
elif "Comparison" in page:
    from pages.comparison import show
    show()
elif "Error" in page:
    from pages.error_explorer import show
    show()
else:
    from pages.about import show
    show()
