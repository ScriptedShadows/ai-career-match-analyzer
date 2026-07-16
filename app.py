"""
app.py — CareerMatch AI
World-class handcrafted UI. Run: streamlit run app.py
"""
from __future__ import annotations
import logging, os, sys
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL","INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

if not os.getenv("OPENAI_API_KEY"):
    st.error("⚠️ OPENAI_API_KEY not found. Add it to your .env file.")
    st.stop()

sys.path.insert(0, os.path.dirname(__file__))
from src.analyzer import AnalysisResult, CareerMatchAnalyzer
from src.embeddings import EmbeddingStore
from src.pdf_parser import PDFParseError, extract_text_from_bytes
from src.report_generator import generate_pdf_report

st.set_page_config(page_title="CareerMatch", page_icon="◈",
                   layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&display=swap');

:root {
  --bg:        #0e0f11;
  --bg2:       #141519;
  --bg3:       #1c1d23;
  --border:    #2a2b33;
  --border2:   #33343e;
  --text:      #f0f0f5;
  --muted:     #6b6d7d;
  --muted2:    #9394a5;
  --accent:    #7c6af5;
  --accent2:   #a89bf7;
  --green:     #34d399;
  --amber:     #fbbf24;
  --red:       #f87171;
  --green-bg:  rgba(52,211,153,0.08);
  --amber-bg:  rgba(251,191,36,0.08);
  --red-bg:    rgba(248,113,113,0.08);
}

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"], .stApp {
  font-family: 'DM Sans', sans-serif;
  background: var(--bg);
  color: var(--text);
  -webkit-font-smoothing: antialiased;
}

#MainMenu, footer, header, .stDeployButton,
div[data-testid="stToolbar"] { display: none !important; }
section[data-testid="stSidebar"] { display: none !important; }

.block-container {
  padding: 0 !important;
  max-width: 100% !important;
}

/* ─── SCROLLBAR ─── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg2); }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 3px; }

/* ─── NAV ─── */
.nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 48px;
  height: 60px;
  border-bottom: 1px solid var(--border);
  background: rgba(14,15,17,0.8);
  backdrop-filter: blur(12px);
  position: sticky;
  top: 0;
  z-index: 100;
}
.nav-logo {
  font-family: 'Syne', sans-serif;
  font-size: 1.1rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: var(--text);
}
.nav-logo em { color: var(--accent2); font-style: normal; }
.nav-pill {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted2);
  background: var(--bg3);
  border: 1px solid var(--border2);
  padding: 4px 12px;
  border-radius: 99px;
}

/* ─── HERO ─── */
.hero {
  padding: 80px 48px 64px;
  max-width: 860px;
}
.hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--accent2);
  background: rgba(124,106,245,0.1);
  border: 1px solid rgba(124,106,245,0.2);
  padding: 4px 14px;
  border-radius: 99px;
  margin-bottom: 24px;
}
.hero h1 {
  font-family: 'Syne', sans-serif;
  font-size: clamp(2.4rem, 5vw, 3.6rem);
  font-weight: 800;
  letter-spacing: -0.04em;
  line-height: 1.05;
  color: var(--text);
  margin: 0 0 20px 0;
}
.hero h1 span {
  background: linear-gradient(135deg, #a89bf7 0%, #7c6af5 50%, #5e8bff 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
.hero-sub {
  font-size: 1.05rem;
  color: var(--muted2);
  line-height: 1.65;
  max-width: 520px;
  font-weight: 300;
}

/* ─── UPLOAD GRID ─── */
.upload-section {
  padding: 0 48px 48px;
}
.upload-label {
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 8px;
  display: flex;
  align-items: center;
  gap: 6px;
}
.upload-label span {
  width: 18px; height: 18px;
  background: var(--bg3);
  border: 1px solid var(--border2);
  border-radius: 5px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.6rem;
  font-weight: 700;
  color: var(--muted2);
}
.file-ok {
  display: flex;
  align-items: center;
  gap: 10px;
  background: var(--green-bg);
  border: 1px solid rgba(52,211,153,0.2);
  border-radius: 8px;
  padding: 8px 14px;
  font-size: 0.8rem;
  color: var(--green);
  font-weight: 500;
  margin-top: 8px;
}
.char-hint {
  font-size: 0.72rem;
  margin-top: 6px;
  font-weight: 500;
}

/* ─── STREAMLIT BUTTON OVERRIDES ─── */
.stButton > button {
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.875rem !important;
  border-radius: 10px !important;
  transition: all 0.18s ease !important;
  cursor: pointer !important;
}
.stButton > button[kind="primary"] {
  background: var(--accent) !important;
  color: white !important;
  border: none !important;
  padding: 0.7rem 2rem !important;
  box-shadow: 0 0 0 0 rgba(124,106,245,0) !important;
}
.stButton > button[kind="primary"]:hover {
  background: #6a58e8 !important;
  box-shadow: 0 0 24px rgba(124,106,245,0.35) !important;
  transform: translateY(-1px) !important;
}
.stButton > button[kind="primary"]:disabled {
  background: var(--bg3) !important;
  color: var(--muted) !important;
  box-shadow: none !important;
}
.stButton > button[kind="secondary"] {
  background: var(--bg3) !important;
  color: var(--muted2) !important;
  border: 1px solid var(--border2) !important;
  padding: 0.55rem 1.2rem !important;
}
.stButton > button[kind="secondary"]:hover {
  color: var(--text) !important;
  border-color: var(--muted) !important;
}

/* ─── INPUT OVERRIDES ─── */
.stTextArea > label, .stFileUploader > label, .stTextInput > label {
  display: none !important;
}
.stTextArea textarea {
  background: var(--bg2) !important;
  border: 1px solid var(--border2) !important;
  border-radius: 12px !important;
  color: var(--text) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.875rem !important;
  line-height: 1.6 !important;
  resize: none !important;
  transition: border-color 0.2s !important;
}
.stTextArea textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(124,106,245,0.15) !important;
  outline: none !important;
}
.stTextArea textarea::placeholder { color: var(--muted) !important; }

div[data-testid="stFileUploader"] > div {
  background: var(--bg2) !important;
  border: 1px dashed var(--border2) !important;
  border-radius: 12px !important;
  transition: border-color 0.2s !important;
}
div[data-testid="stFileUploader"] > div:hover {
  border-color: var(--accent) !important;
}
div[data-testid="stFileUploader"] p,
div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] small {
  color: var(--muted2) !important;
}

.stTextInput input {
  background: var(--bg2) !important;
  border: 1px solid var(--border2) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.875rem !important;
}
.stTextInput input:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(124,106,245,0.15) !important;
}
.stTextInput input::placeholder { color: var(--muted) !important; }

/* ─── HINT BOX ─── */
.hint-box {
  display: flex;
  align-items: center;
  gap: 12px;
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 16px;
  font-size: 0.8rem;
  color: var(--muted2);
  margin-top: 12px;
}

/* ─── LEFT PANEL (fixed score sidebar) ─── */
.score-panel {
  width: 280px;
  min-width: 280px;
  border-right: 1px solid var(--border);
  padding: 32px 24px;
  position: sticky;
  top: 60px;
  height: calc(100vh - 60px);
  overflow-y: auto;
  background: var(--bg);
}
.score-panel-title {
  font-size: 0.65rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 20px;
}
.big-score {
  display: flex;
  align-items: baseline;
  gap: 4px;
  margin-bottom: 6px;
}
.big-score-num {
  font-family: 'Syne', sans-serif;
  font-size: 3.4rem;
  font-weight: 800;
  line-height: 1.1;
  letter-spacing: -0.04em;
  overflow: visible;
}
.big-score-denom {
  font-size: 1.1rem;
  color: var(--muted);
  font-weight: 400;
  letter-spacing: -0.02em;
}
.score-verdict {
  font-size: 0.8rem;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 6px;
  display: inline-block;
  margin-bottom: 12px;
}
.verdict-strong { background: var(--green-bg); color: var(--green); }
.verdict-partial { background: var(--amber-bg); color: var(--amber); }
.verdict-weak   { background: var(--red-bg);   color: var(--red);   }
.score-summary-text {
  font-size: 0.8rem;
  color: var(--muted2);
  line-height: 1.6;
  font-weight: 300;
  padding-bottom: 20px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 20px;
}
.panel-section-label {
  font-size: 0.62rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 14px;
}
.cat-row { margin-bottom: 14px; }
.cat-row-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 5px;
}
.cat-row-name { font-size: 0.77rem; font-weight: 500; color: var(--muted2); }
.cat-row-score { font-size: 0.77rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.track { height: 3px; background: var(--bg3); border-radius: 99px; overflow: hidden; }
.track-fill { height: 100%; border-radius: 99px; }
.t-green { background: var(--green); }
.t-amber { background: var(--amber); }
.t-red   { background: var(--red); }
.c-green { color: var(--green); }
.c-amber { color: var(--amber); }
.c-red   { color: var(--red); }

/* ─── SECTION ─── */
.section-hd {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 16px;
}
.section-hd h3 {
  font-family: 'Syne', sans-serif;
  font-size: 0.9rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: var(--text);
  margin: 0;
  display: flex;
  align-items: center;
  gap: 10px;
}
.section-hd h3::before {
  content: '';
  width: 3px; height: 14px;
  border-radius: 99px;
  display: block;
}
.hd-purple::before { background: var(--accent2); }
.hd-green::before  { background: var(--green); }
.hd-red::before    { background: var(--red); }
.hd-amber::before  { background: var(--amber); }
.hd-blue::before   { background: #60a5fa; }
.section-count {
  font-size: 0.7rem;
  font-weight: 600;
  color: var(--muted);
  background: var(--bg3);
  border: 1px solid var(--border);
  padding: 2px 9px;
  border-radius: 99px;
}

/* ─── CAT CARDS (4-up) ─── */
.cat-card {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 20px 18px;
  transition: border-color 0.2s, transform 0.2s;
  cursor: default;
}
.cat-card:hover { border-color: var(--border2); transform: translateY(-2px); }
.cat-card-label {
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 10px;
}
.cat-card-score {
  font-family: 'Syne', sans-serif;
  font-size: 2.4rem;
  font-weight: 800;
  line-height: 1;
  letter-spacing: -0.04em;
  margin-bottom: 10px;
}
.cat-card-bar {
  height: 3px;
  background: var(--bg3);
  border-radius: 99px;
  overflow: hidden;
  margin-bottom: 12px;
}
.cat-card-bar-fill { height: 100%; border-radius: 99px; }
.cat-card-note {
  font-size: 0.75rem;
  color: var(--muted2);
  line-height: 1.55;
  font-weight: 300;
  margin-bottom: 12px;
}
.tag-row { display: flex; flex-wrap: wrap; gap: 5px; }
.tag { font-size: 0.67rem; font-weight: 500; padding: 2px 8px; border-radius: 5px; }
.tag-g { background: var(--green-bg); color: var(--green); }
.tag-r { background: var(--red-bg);   color: var(--red);   }

/* ─── ITEM ROWS ─── */
.item-list { display: flex; flex-direction: column; gap: 2px; }
.item-row {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  padding: 14px 18px;
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 10px;
  transition: border-color 0.15s;
}
.item-row:hover { border-color: var(--border2); }
.item-icon {
  width: 22px; height: 22px;
  border-radius: 6px;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.68rem;
  font-weight: 800;
  flex-shrink: 0;
  margin-top: 1px;
  font-variant-numeric: tabular-nums;
}
.icon-check { background: var(--green-bg); color: var(--green); }
.icon-x     { background: var(--red-bg);   color: var(--red);   }
.icon-warn  { background: var(--amber-bg);  color: var(--amber); }
.icon-num   { background: rgba(124,106,245,0.12); color: var(--accent2); }
.item-body { flex: 1; min-width: 0; }
.item-title { font-size: 0.855rem; font-weight: 600; color: var(--text); margin-bottom: 3px; line-height: 1.4; }
.item-sub { font-size: 0.765rem; color: var(--muted2); line-height: 1.5; font-weight: 300; }
.item-badge {
  flex-shrink: 0;
  font-size: 0.65rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  padding: 2px 8px;
  border-radius: 5px;
  align-self: flex-start;
  margin-top: 2px;
  text-transform: uppercase;
}
.badge-high { background: var(--red-bg); color: var(--red); }
.badge-med  { background: var(--amber-bg); color: var(--amber); }
.badge-low  { background: var(--bg3); color: var(--muted2); }

/* ─── KEYWORD GRID ─── */
.kw-grid { display: flex; flex-wrap: wrap; gap: 8px; }
.kw {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--text);
  background: var(--bg2);
  border: 1px solid var(--border2);
  padding: 6px 14px;
  border-radius: 8px;
  transition: border-color 0.15s, background 0.15s;
}
.kw:hover { border-color: var(--accent); background: rgba(124,106,245,0.08); }
.kw-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--red); flex-shrink: 0; }

/* ─── DOWNLOAD BANNER ─── */
.dl-banner {
  background: var(--bg2);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 28px 32px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  margin-top: 40px;
  position: relative;
  overflow: hidden;
}
.dl-banner::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0; bottom: 0;
  background: radial-gradient(ellipse at top left, rgba(124,106,245,0.08) 0%, transparent 60%);
  pointer-events: none;
}
.dl-banner-text h3 {
  font-family: 'Syne', sans-serif;
  font-size: 1.05rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
  margin: 0 0 5px 0;
}
.dl-banner-text p { font-size: 0.8rem; color: var(--muted2); margin: 0; font-weight: 300; }
.stDownloadButton > button {
  background: var(--accent) !important;
  color: white !important;
  border: none !important;
  border-radius: 10px !important;
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.875rem !important;
  padding: 0.65rem 1.75rem !important;
  white-space: nowrap !important;
  transition: all 0.18s !important;
}
.stDownloadButton > button:hover {
  background: #6a58e8 !important;
  box-shadow: 0 0 20px rgba(124,106,245,0.3) !important;
  transform: translateY(-1px) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def score_meta(s: int):
    if s >= 75: return "var(--green)", "t-green", "c-green", "verdict-strong", "Strong Match"
    if s >= 50: return "var(--amber)", "t-amber", "c-amber", "verdict-partial", "Partial Match"
    return "var(--red)", "t-red", "c-red", "verdict-weak", "Weak Match"


# ══════════════════════════════════════════════════════════════════════════════
# INPUT PAGE
# ══════════════════════════════════════════════════════════════════════════════
if "result" not in st.session_state:

    st.markdown("""
<nav class="nav">
<div class="nav-logo">career<em>match</em></div>
<div class="nav-pill">AI Resume Analyzer</div>
</nav>
""", unsafe_allow_html=True)

    st.markdown("""
<div class="hero">
<div class="hero-eyebrow">◈ AI-Powered · RAG Pipeline · GPT-4o-mini</div>
<h1>Know your match<br><span>before you apply.</span></h1>
<p class="hero-sub">
Upload your resume and paste any job description.
Get a detailed match score, gap analysis, and the exact
ATS keywords you're missing — in under 30 seconds.
</p>
</div>
""", unsafe_allow_html=True)

    st.markdown('<div class="upload-section">', unsafe_allow_html=True)

    # ── Centered single-column layout ──
    _, center, _ = st.columns([1, 3, 1])

    with center:
        st.markdown('<div class="upload-label"><span>01</span> Your Resume</div>',
                    unsafe_allow_html=True)
        uploaded_file = st.file_uploader("resume", type=["pdf"],
                                          label_visibility="collapsed")
        if uploaded_file:
            st.markdown(
                f'<div class="file-ok">'
                f'<svg width="14" height="14" viewBox="0 0 14 14" fill="none">'
                f'<circle cx="7" cy="7" r="7" fill="rgba(52,211,153,0.2)"/>'
                f'<path d="M4 7l2 2 4-4" stroke="#34d399" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
                f'</svg>'
                f'{uploaded_file.name} · {uploaded_file.size/1024:.0f} KB'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

        st.markdown('<div class="upload-label"><span>02</span> Job Description</div>',
                    unsafe_allow_html=True)
        job_description = st.text_area("jd", height=220, label_visibility="collapsed",
            placeholder="Paste the full job description — responsibilities, requirements, qualifications…")
        if job_description:
            n = len(job_description)
            ok = n > 500
            color = "var(--green)" if ok else "var(--amber)"
            msg = f"{n:,} chars · {'Good to go ✓' if ok else 'Paste the full JD for best results'}"
            st.markdown(f'<div class="char-hint" style="color:{color};">{msg}</div>',
                        unsafe_allow_html=True)

        st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

        st.markdown('<div class="upload-label"><span>03</span> Job Title (for report)</div>',
                    unsafe_allow_html=True)
        job_title_input = st.text_input("title", placeholder="e.g. Data Engineer at Stripe",
                                         label_visibility="collapsed")

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        go = st.button("Analyze →", type="primary", use_container_width=True,
                       disabled=not (uploaded_file and job_description.strip()))

    if not (uploaded_file and job_description.strip()):
        st.markdown("""
<div class="hint-box">
<svg width="16" height="16" viewBox="0 0 16 16" fill="none">
<circle cx="8" cy="8" r="7.5" stroke="#6b6d7d"/>
<path d="M8 7v4M8 5.5v.5" stroke="#6b6d7d" stroke-width="1.3" stroke-linecap="round"/>
</svg>
Upload a PDF resume and paste a job description to begin your analysis.
</div>""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    if go and uploaded_file and job_description.strip():
        loader = st.empty()
        loader.markdown("""
<style>
.loader-overlay {
    position: fixed; inset: 0; z-index: 9999;
    background: var(--bg);
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    gap: 32px;
}
.loader-ring {
    width: 56px; height: 56px;
    border: 2px solid var(--border2);
    border-top-color: var(--accent2);
    border-radius: 50%;
    animation: spin 0.9s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
.loader-steps { display: flex; flex-direction: column; gap: 10px; min-width: 280px; }
.loader-step {
    display: flex; align-items: center; gap: 12px;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.82rem; font-weight: 400;
    color: var(--muted);
    opacity: 0;
    animation: fadein 0.4s ease forwards;
}
.loader-step.s1 { animation-delay: 0.1s; }
.loader-step.s2 { animation-delay: 0.9s; }
.loader-step.s3 { animation-delay: 1.8s; }
.loader-step.s4 { animation-delay: 2.8s; }
@keyframes fadein { to { opacity: 1; color: var(--muted2); } }
.loader-step-dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--border2); flex-shrink: 0;
    animation: dotpulse 0.4s ease forwards;
    animation-delay: inherit;
}
@keyframes dotpulse { to { background: var(--accent2); } }
.loader-title {
    font-family: 'Syne', sans-serif;
    font-size: 1rem; font-weight: 700;
    color: var(--text); letter-spacing: -0.02em;
}
</style>
<div class="loader-overlay">
<div style="text-align:center;">
<div class="loader-ring" style="margin:0 auto 20px;"></div>
<div class="loader-title">Analyzing your resume</div>
</div>
<div class="loader-steps">
<div class="loader-step s1"><div class="loader-step-dot"></div>Extracting text from PDF</div>
<div class="loader-step s2"><div class="loader-step-dot"></div>Building semantic embeddings</div>
<div class="loader-step s3"><div class="loader-step-dot"></div>Running RAG retrieval pipeline</div>
<div class="loader-step s4"><div class="loader-step-dot"></div>Generating analysis with GPT-4o-mini</div>
</div>
</div>
""", unsafe_allow_html=True)

        try:
            resume_text = extract_text_from_bytes(uploaded_file.read())
            store = EmbeddingStore()
            analyzer = CareerMatchAnalyzer(store=store, model="gpt-4o-mini")
            result = analyzer.analyze(resume_text, job_description)
            st.session_state["result"] = result
            st.session_state["job_title"] = job_title_input.strip() or "Target Role"
            analyzer.cleanup()
            loader.empty()
            st.rerun()
        except PDFParseError as e:
            loader.empty()
            st.error(f"PDF Error: {e}")
        except Exception as e:
            loader.empty()
            st.error(f"Error: {e}")
            logger.exception("Analysis error")


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS PAGE
# ══════════════════════════════════════════════════════════════════════════════
else:
    result: AnalysisResult = st.session_state["result"]
    job_title: str = st.session_state.get("job_title", "Target Role")

    score = result.overall_score
    hex_col, t_cls, c_cls, v_cls, v_label = score_meta(score)

    cats = [
        ("Technical",   result.technical_skills, "35%"),
        ("Experience",  result.experience,        "30%"),
        ("Education",   result.education,         "15%"),
        ("Soft Skills", result.soft_skills,       "20%"),
    ]

    # Build sidebar mini-cat rows — NO leading whitespace (4+ spaces = markdown code block)
    cat_rows_html = ""
    for name, cat, wt in cats:
        _, tc, cc, _, _ = score_meta(cat.score)
        cat_rows_html += (
            f'<div class="cat-row">'
            f'<div class="cat-row-header">'
            f'<span class="cat-row-name">{name} <span style="color:var(--muted);font-size:0.65rem;">·{wt}</span></span>'
            f'<span class="cat-row-score {cc}">{cat.score}</span>'
            f'</div>'
            f'<div class="track"><div class="track-fill {tc}" style="width:{cat.score}%;"></div></div>'
            f'</div>'
        )

    # Inject fixed sidebar + nav via HTML, then CSS offset pushes Streamlit content right
    st.markdown(
        f'<style>'
        f'section.main > div.block-container {{'
        f'margin-left: 280px !important;'
        f'padding: 0 !important;'
        f'max-width: calc(100% - 280px) !important;'
        f'background: var(--bg);'
        f'min-height: 100vh;'
        f'}}'
        f'</style>'
        f'<nav class="nav" style="margin-left:-280px;width:100vw;">'
        f'<div class="nav-logo">career<em>match</em></div>'
        f'<div style="display:flex;align-items:center;gap:10px;">'
        f'<span style="font-size:0.8rem;color:var(--muted2);">{job_title}</span>'
        f'<div class="nav-pill">{score}/100</div>'
        f'</div>'
        f'</nav>'
        f'<div class="score-panel" style="position:fixed;top:60px;left:0;z-index:90;">'
        f'<div class="score-panel-title">Match Score</div>'
        f'<div class="big-score">'
        f'<span class="big-score-num" style="color:{hex_col};">{score}</span>'
        f'<span class="big-score-denom">/100</span>'
        f'</div>'
        f'<span class="score-verdict {v_cls}">{v_label}</span>'
        f'<div class="score-summary-text">{result.overall_summary}</div>'
        f'<div class="panel-section-label">By Category</div>'
        f'{cat_rows_html}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Top bar ──────────────────────────────────────────────────────────────
    tb1, tb2 = st.columns([5, 1])
    with tb1:
        st.markdown(
            f'<div style="padding:36px 0 0 0;">'
            f'<div style="font-size:0.68rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;color:var(--muted);margin-bottom:6px;">Analysis Results</div>'
            f'<h2 style="font-family:\'Syne\',sans-serif;font-size:1.4rem;font-weight:700;letter-spacing:-0.03em;color:var(--text);margin:0;">{job_title}</h2>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with tb2:
        st.markdown("<div style='padding-top:36px;'>", unsafe_allow_html=True)
        if st.button("← New", type="secondary"):
            del st.session_state["result"]
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1px;background:var(--border);margin:20px 0 36px;'></div>",
                unsafe_allow_html=True)

    # ── Category breakdown ───────────────────────────────────────────────────
    st.markdown(
        '<div class="section-hd"><h3 class="hd-purple">Score Breakdown</h3></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4, gap="small")
    for col, (name, cat, wt) in zip([c1, c2, c3, c4], cats):
        _, tc, cc, _, _ = score_meta(cat.score)
        m_tags = "".join(f'<span class="tag tag-g">{i}</span>' for i in cat.matched_items[:3])
        r_tags = "".join(f'<span class="tag tag-r">{i}</span>' for i in cat.missing_items[:2])
        with col:
            st.markdown(
                f'<div class="cat-card">'
                f'<div class="cat-card-label">{name} · {wt}</div>'
                f'<div class="cat-card-score {cc}">{cat.score}</div>'
                f'<div class="cat-card-bar"><div class="cat-card-bar-fill {tc}" style="width:{cat.score}%;"></div></div>'
                f'<div class="cat-card-note">{cat.reasoning}</div>'
                + (f'<div class="tag-row">{m_tags}{r_tags}</div>' if m_tags or r_tags else '')
                + '</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:40px;'></div>", unsafe_allow_html=True)

    # ── Two-column detail layout ──────────────────────────────────────────────
    left, right = st.columns([1, 1], gap="large")

    with left:
        # Strengths
        st.markdown(
            f'<div class="section-hd"><h3 class="hd-green">Key Strengths</h3>'
            f'<span class="section-count">{len(result.key_strengths)}</span></div>',
            unsafe_allow_html=True,
        )
        rows = "".join(
            f'<div class="item-row">'
            f'<div class="item-icon icon-check">✓</div>'
            f'<div class="item-body"><div class="item-title">{s}</div></div>'
            f'</div>'
            for s in result.key_strengths
        )
        st.markdown(f'<div class="item-list">{rows}</div>', unsafe_allow_html=True)

        st.markdown("<div style='height:32px;'></div>", unsafe_allow_html=True)

        # Recommendations
        st.markdown(
            f'<div class="section-hd"><h3 class="hd-blue">Recommendations</h3>'
            f'<span class="section-count">{len(result.recommendations)}</span></div>',
            unsafe_allow_html=True,
        )
        rows = "".join(
            f'<div class="item-row">'
            f'<div class="item-icon icon-num">{i}</div>'
            f'<div class="item-body"><div class="item-title">{r}</div></div>'
            f'</div>'
            for i, r in enumerate(result.recommendations, 1)
        )
        st.markdown(f'<div class="item-list">{rows}</div>', unsafe_allow_html=True)

    with right:
        # Gaps
        n_gaps = len(result.critical_gaps) + len(result.nice_to_have_gaps)
        st.markdown(
            f'<div class="section-hd"><h3 class="hd-red">Gap Analysis</h3>'
            f'<span class="section-count">{n_gaps} gaps found</span></div>',
            unsafe_allow_html=True,
        )
        gap_rows = ""
        for i, g in enumerate(result.critical_gaps):
            badge = "badge-high" if i < 2 else "badge-med"
            label = "High" if i < 2 else "Med"
            gap_rows += (
                f'<div class="item-row">'
                f'<div class="item-icon icon-x">✗</div>'
                f'<div class="item-body">'
                f'<div class="item-title">{g}</div>'
                f'<div class="item-sub">Must-have requirement missing from resume</div>'
                f'</div>'
                f'<span class="item-badge {badge}">{label}</span>'
                f'</div>'
            )
        for g in result.nice_to_have_gaps:
            gap_rows += (
                f'<div class="item-row">'
                f'<div class="item-icon icon-warn">~</div>'
                f'<div class="item-body">'
                f'<div class="item-title">{g}</div>'
                f'<div class="item-sub">Nice-to-have — strengthens your application</div>'
                f'</div>'
                f'<span class="item-badge badge-low">Low</span>'
                f'</div>'
            )
        st.markdown(f'<div class="item-list">{gap_rows}</div>', unsafe_allow_html=True)

        st.markdown("<div style='height:32px;'></div>", unsafe_allow_html=True)

        # ATS Keywords
        st.markdown(
            f'<div class="section-hd"><h3 class="hd-amber">ATS Keywords Missing</h3>'
            f'<span class="section-count">{len(result.ats_keywords_to_add)}</span></div>'
            f'<div style="font-size:0.78rem;color:var(--muted2);margin-bottom:14px;font-weight:300;">'
            f'Add these exact phrases to pass automated resume screening.'
            f'</div>',
            unsafe_allow_html=True,
        )
        kw_html = "".join(
            f'<span class="kw"><span class="kw-dot"></span>{k}</span>'
            for k in result.ats_keywords_to_add
        )
        st.markdown(f'<div class="kw-grid">{kw_html}</div>', unsafe_allow_html=True)

    # ── Download ──────────────────────────────────────────────────────────────
    st.markdown("""
<div class="dl-banner">
<div class="dl-banner-text">
<h3>Export your analysis report</h3>
<p>Formatted PDF with score breakdown, gap analysis, recommendations, and ATS keywords.</p>
</div>
</div>""", unsafe_allow_html=True)

    dl, _ = st.columns([1, 4])
    with dl:
        pdf = generate_pdf_report(result, job_title=job_title)
        st.download_button("Download PDF →", data=pdf,
            file_name=f"careermatch_{job_title.replace(' ', '_')[:20]}.pdf",
            mime="application/pdf", use_container_width=True)

    st.markdown("<div style='height:60px;'></div>", unsafe_allow_html=True)
