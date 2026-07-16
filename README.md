# 🎯 AI Career Match Analyzer

An AI-powered web application that analyzes how well a resume matches a job description using a **RAG (Retrieval-Augmented Generation)** pipeline backed by **OpenAI GPT-4o-mini** and **ChromaDB**.

Built as a portfolio project by an MS Information Systems student at UMD, targeting AI Engineer and Data Analyst roles.

---

## 📸 Screenshots

### Main Input Screen
> Upload your resume PDF and paste the job description side-by-side. Clean, minimal UI with a settings sidebar showing the architecture stack.

### Overall Match Score
> Large score gauge (color-coded green/amber/red) with a one-paragraph summary and progress bar.

### Category Breakdown
> Four score cards: Technical Skills (35%), Experience (30%), Education (15%), Soft Skills (20%) — each with individual progress bars.

### Gap Analysis
> Expandable sections showing critical gaps (red), nice-to-have gaps (amber), actionable recommendations (green), and ATS keyword badges.

### PDF Report
> One-click download generates a formatted PDF report with all analysis sections, suitable for sharing with a career coach or mentor.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Streamlit UI (app.py)                │
│   File Upload │ JD Textarea │ Score Display │ PDF Export  │
└───────────────────────────┬─────────────────────────────┘
                            │
                ┌───────────▼────────────┐
                │   pdf_parser.py         │
                │   pdfplumber + PyPDF2   │
                │   (text extraction)     │
                └───────────┬────────────┘
                            │
         ┌──────────────────▼──────────────────────┐
         │              embeddings.py               │
         │  LangChain RecursiveTextSplitter         │
         │  OpenAI text-embedding-3-small           │
         │  ChromaDB (local persistent store)       │
         └──────────────────┬──────────────────────┘
                            │  RAG: semantic retrieval
         ┌──────────────────▼──────────────────────┐
         │              analyzer.py                 │
         │  4 retrieval queries → relevant chunks   │
         │  Structured system prompt                │
         │  GPT-4o-mini → JSON → AnalysisResult     │
         └──────────────────┬──────────────────────┘
                            │
         ┌──────────────────▼──────────────────────┐
         │          report_generator.py             │
         │  ReportLab → formatted PDF report        │
         └─────────────────────────────────────────┘
```

### Why RAG instead of just sending the full text?

1. **Context window management** — Long resumes + JDs can exceed token limits. Chunking + retrieval focuses on the most semantically relevant sections.
2. **Targeted retrieval** — 4 different queries (technical skills, experience, education, soft skills) pull the most relevant resume chunks for each analysis dimension.
3. **Portfolio value** — RAG is a core pattern in production AI systems. This project demonstrates real vector DB usage.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### 1. Clone & set up environment

```bash
git clone https://github.com/yourusername/ai-career-match-analyzer.git
cd ai-career-match-analyzer

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API key

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

```env
OPENAI_API_KEY=sk-your-key-here
```

### 3. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📁 Project Structure

```
ai-career-match-analyzer/
├── app.py                    # Streamlit frontend
├── src/
│   ├── __init__.py
│   ├── pdf_parser.py         # PDF text extraction (pdfplumber + PyPDF2)
│   ├── embeddings.py         # Text chunking, OpenAI embeddings, ChromaDB
│   ├── analyzer.py           # RAG pipeline + GPT-4o-mini analysis
│   └── report_generator.py   # ReportLab PDF report generation
├── tests/
│   ├── __init__.py
│   ├── test_pdf_parser.py    # Unit tests for PDF extraction
│   └── test_analyzer.py      # Unit tests with mocked LLM/store
├── reports/                  # Generated PDF reports (gitignored)
├── chroma_db/                # ChromaDB persistence (gitignored)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 🔧 Module Documentation

### `src/pdf_parser.py`
Extracts text from resume PDFs using **pdfplumber** (primary) with **PyPDF2** as fallback.
- Handles multi-page documents
- Cleans up whitespace and encoding artifacts
- Raises `PDFParseError` with helpful messages for scanned/encrypted PDFs

### `src/embeddings.py`
Manages the vector store lifecycle.
- Chunks text with `RecursiveCharacterTextSplitter` (500 chars, 100 overlap)
- Embeds with `text-embedding-3-small` via LangChain
- Stores in **ChromaDB** with cosine similarity metric
- Session-scoped collection names prevent concurrent user interference
- `cleanup_session()` removes collections after analysis

### `src/analyzer.py`
Orchestrates the full RAG pipeline.
- Validates inputs before any API calls
- Runs 4 targeted retrieval queries for focused context
- Crafted system prompt with explicit scoring rubric and JSON schema
- Parses + validates response into `AnalysisResult` Pydantic model
- Retry logic (tenacity) handles transient API failures

### `src/report_generator.py`
Generates formatted PDF reports with ReportLab.
- Color-coded scores (green/amber/red)
- Category score table
- All analysis sections formatted for readability
- Returns raw bytes for `st.download_button`

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

Tests use mocks for all external APIs (no API key needed):
```
tests/test_pdf_parser.py::TestCleanText::test_collapses_multiple_blank_lines PASSED
tests/test_pdf_parser.py::TestCleanText::test_replaces_tabs PASSED
tests/test_analyzer.py::TestCareerMatchAnalyzer::test_analyze_returns_result PASSED
tests/test_analyzer.py::TestCareerMatchAnalyzer::test_analyze_raises_on_short_resume PASSED
...
```

---

## 💡 Walkthrough for Recruiters

When walking through this project in an interview, here's the narrative:

> "I built an end-to-end AI application that demonstrates RAG architecture, vector databases, LLM prompt engineering, and production Python practices.
>
> The pipeline starts with PDF extraction using pdfplumber, then chunks the text and creates embeddings using OpenAI's text-embedding-3-small model. I store those embeddings in ChromaDB locally — no server needed, which makes the demo portable.
>
> For the analysis, instead of just sending the full documents to GPT-4o-mini, I run 4 targeted semantic searches to pull the most relevant resume chunks for each evaluation dimension: technical skills, experience, education, and soft skills. This is the RAG pattern — it's more token-efficient and produces more focused analysis.
>
> I engineered the system prompt to include an explicit scoring rubric and require JSON output validated by a Pydantic model. This makes the output reliable and structured enough to drive the UI components.
>
> The Streamlit frontend shows the score breakdown with progress bars, expandable analysis sections, and a one-click PDF report download generated by ReportLab."

---

## 🔮 Potential Extensions

- **Resume rewriter**: Auto-generate an improved resume section targeting the role
- **Multi-job comparison**: Analyze one resume against multiple JDs simultaneously
- **LinkedIn scraper**: Auto-fetch JD from a LinkedIn URL
- **Streaming output**: Stream the LLM response token-by-token in the UI
- **User accounts**: Supabase auth + history of past analyses
- **Fine-tuned scoring**: Domain-specific scoring for engineering vs. non-engineering roles

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `openai` | API client for embeddings + chat |
| `langchain` + `langchain-openai` | RAG pipeline orchestration |
| `chromadb` | Local vector store |
| `langchain-chroma` | LangChain ↔ ChromaDB adapter |
| `pdfplumber` | Primary PDF text extraction |
| `PyPDF2` | Fallback PDF extraction |
| `reportlab` | PDF report generation |
| `streamlit` | Web UI |
| `pydantic` | Structured output validation |
| `tenacity` | API retry logic |
| `python-dotenv` | Environment variable management |

---

## 📝 License

MIT License — feel free to fork and adapt for your own job search!
