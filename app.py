"""Streamlit Web Application for FAKTRIX — AI-Based Fake News Detector (Team Manila)."""

from __future__ import annotations

import streamlit as st

from src.predict import FaktrixPredictor

st.set_page_config(
    page_title="FAKTRIX | AI-Based Fake News Detector",
    page_icon="🛡️",
    layout="wide",
)

# DOOMSNIGHT Emerald & Gold Theme Styling
st.markdown(
    """
    <style>
    .stApp { background-color: #0b1f14; color: #f1f5f9; }
    .faktrix-header {
        background: linear-gradient(135deg, #0f2c1c 0%, #164e32 100%);
        border-left: 5px solid #fbbf24;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
    }
    .verdict-real {
        background-color: #0e3b26; border: 1px solid #34d399;
        padding: 1rem 1.25rem; border-radius: 10px;
    }
    .verdict-fake {
        background-color: #3b1717; border: 1px solid #f87171;
        padding: 1rem 1.25rem; border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="faktrix-header">
        <h1 style="margin:0; color:#f8fafc;">🛡️ FAKTRIX — AI-Based Fake News Detector</h1>
        <p style="margin:0.35rem 0 0 0; color:#a7f3d0;">
            DOOMSNIGHT ML Sprint 2026 &nbsp;·&nbsp; <b>Team Manila</b> (Arkadip Panja · Dibyashree Sarkar · Sucheta Mandal)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor() -> FaktrixPredictor:
    return FaktrixPredictor()


SAMPLE_REAL = (
    "National grid operator reports record solar generation during spring quarter",
    "Grid dispatch logs released this week show photovoltaic installations supplied twenty-eight percent of daytime electricity demand between March and May. Engineers attributed the milestone to newly commissioned utility-scale plants and upgraded transmission substations.",
)
SAMPLE_FAKE = (
    "URGENT: BANKS FREEZING EVERY SAVINGS ACCOUNT AT 5 PM TODAY!!",
    "DO NOT IGNORE THIS!! A friend of a bank manager just confirmed all ATMs will shut down permanently tonight! Withdraw all your cash RIGHT NOW and warn your entire family before they delete this post!!",
)

col_btn1, col_btn2, _ = st.columns([1.2, 1.2, 3.6])
if col_btn1.button("Load Sample Authentic News"):
    st.session_state["title_input"] = SAMPLE_REAL[0]
    st.session_state["body_input"] = SAMPLE_REAL[1]
if col_btn2.button("Load Sample Fake News"):
    st.session_state["title_input"] = SAMPLE_FAKE[0]
    st.session_state["body_input"] = SAMPLE_FAKE[1]

title = st.text_input("News Headline (optional)", key="title_input", placeholder="Paste headline here...")
body = st.text_area("Article Text or Claim", key="body_input", height=180, placeholder="Paste news article body here...")

if st.button("Analyze Credibility", type="primary"):
    if len((body or "").strip()) < 10:
        st.warning("Please enter at least 10 characters of article text to analyze.")
    else:
        try:
            predictor = load_predictor()
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()

        res = predictor.predict(text=body, title=title)
        css_cls = "verdict-real" if res.verdict == "REAL" else "verdict-fake"
        emoji = "✅" if res.verdict == "REAL" else "🚨"

        st.markdown(
            f"""
            <div class="{css_cls}">
                <h2 style="margin:0;">{emoji} Verdict: {res.verdict} ({res.confidence * 100:.1f}% confidence)</h2>
                <p style="margin:0.4rem 0 0 0; opacity:0.9;">
                    Engine: <code>{res.engine}</code> &nbsp;|&nbsp;
                    Real Probability: <b>{res.real_probability * 100:.1f}%</b> &nbsp;|&nbsp;
                    Fake Probability: <b>{res.fake_probability * 100:.1f}%</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(min(max(res.fake_probability, 0.0), 1.0), text="Misinformation Risk Meter")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Top Influential Keywords")
            if res.top_signals:
                for sig in res.top_signals:
                    badge = "🔴 FAKE cue" if sig["direction"] == "FAKE" else "🟢 REAL cue"
                    st.write(f"- **{sig['term']}** — {badge} (`{sig['impact']:+.4f}`)")
            else:
                st.caption("Keyword attributions are shown when using the linear TF-IDF + stylometric engine.")

        with c2:
            st.subheader("Stylometric & Linguistic Cues")
            st.json(res.stylometric_cues)
