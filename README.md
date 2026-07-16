# CareerMatch

**Know your match before you apply.**

Upload a resume PDF, paste a job description, and get an honest read in about 30 seconds: a weighted match score, what's working, what's missing, and the exact ATS keywords the resume should contain — plus a formatted PDF report you can keep.

The scoring is deliberately opinionated: Technical Skills (35%), Experience (30%), Soft Skills (20%), Education (15%), each scored against an explicit rubric rather than vibes. If the resume is a weak match, it says so.

<img src="docs/results.png" alt="CareerMatch results — 92/100 strong match with score breakdown, strengths, and gap analysis" width="900">

## How it works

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

### Why retrieval instead of just sending both documents whole?

1. **Focus.** Four targeted queries (technical skills / experience / education / soft skills) pull the resume chunks that actually matter for each scoring dimension, instead of making the model skim everything at once.
2. **Token discipline.** Long resumes and JDs get chunked (500 chars, 100 overlap) and only the relevant slices reach the prompt.

Design details that took the most iteration:

- **The output is a contract, not prose.** The system prompt demands raw JSON against a fixed schema; the response is validated into a Pydantic `AnalysisResult` before anything renders. A malformed model response fails loudly instead of breaking the UI quietly.
- **Session-scoped vector collections.** Each analysis gets namespaced ChromaDB collections (`resume_chunks_<id>`), so concurrent users can't cross-contaminate, and `cleanup_session()` deletes them afterward.
- **PDF extraction has a fallback chain.** pdfplumber first (better layout handling), PyPDF2 second, and a clear error for scanned/encrypted files instead of a silent empty analysis.
- **Transient API failures retry** with exponential backoff (tenacity) rather than surfacing to the user.

## Quick start

```bash
git clone https://github.com/ScriptedShadows/ai-career-match-analyzer.git
cd ai-career-match-analyzer

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env           # add your OpenAI API key
streamlit run app.py           # → http://localhost:8501
```

## Project structure

```
├── app.py                    # Streamlit frontend
├── src/
│   ├── pdf_parser.py         # PDF text extraction (pdfplumber + PyPDF2)
│   ├── embeddings.py         # Chunking, OpenAI embeddings, ChromaDB
│   ├── analyzer.py           # RAG pipeline + GPT-4o-mini analysis
│   └── report_generator.py   # ReportLab PDF report
├── tests/                    # Unit tests (all external APIs mocked)
├── requirements.txt
└── .env.example
```

## Tests

```bash
pytest tests/ -v
```

All external calls are mocked — the suite runs without an API key. Covers PDF text cleaning, input validation, JSON parsing (including models that wrap output in markdown fences despite being told not to), and the full analyze path.

## Ideas I haven't built yet

- Analyze one resume against multiple JDs at once
- Stream the analysis token-by-token instead of a loading screen
- A resume-rewriter that drafts the missing bullet for each gap

## License

MIT — fork it and adapt it for your own job search.
