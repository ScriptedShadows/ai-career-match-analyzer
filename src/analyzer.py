"""
analyzer.py
-----------
Core RAG pipeline: retrieves relevant context from ChromaDB and calls GPT-4o-mini
to produce a structured career match analysis.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from .embeddings import EmbeddingStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic output schema
# ---------------------------------------------------------------------------


class CategoryScore(BaseModel):
    """Score and reasoning for a single evaluation category."""

    score: int = Field(..., ge=0, le=100, description="Score from 0 to 100")
    reasoning: str = Field(..., description="1-2 sentence explanation of the score")
    matched_items: list[str] = Field(default_factory=list, description="What was found in the resume")
    missing_items: list[str] = Field(default_factory=list, description="What was missing from the resume")


class AnalysisResult(BaseModel):
    """Full structured output from the career match analyzer."""

    overall_score: int = Field(..., ge=0, le=100, description="Weighted overall match score (0-100)")
    overall_summary: str = Field(..., description="2-3 sentence high-level summary of the match")

    # Category breakdowns
    technical_skills: CategoryScore
    experience: CategoryScore
    education: CategoryScore
    soft_skills: CategoryScore

    # Gap analysis
    critical_gaps: list[str] = Field(
        ...,
        description="Top 3-5 skills/experiences in the JD clearly absent from the resume",
    )
    nice_to_have_gaps: list[str] = Field(
        default_factory=list,
        description="Secondary skills that would strengthen the application",
    )

    # Actionable recommendations
    recommendations: list[str] = Field(
        ...,
        description="5-7 concrete, specific actions the candidate can take to improve their fit",
    )

    # ATS keywords
    ats_keywords_to_add: list[str] = Field(
        ...,
        description="Exact keywords from the JD missing from the resume — add these for ATS optimization",
    )

    # Strengths
    key_strengths: list[str] = Field(
        ...,
        description="3-5 resume strengths that align well with this role",
    )


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert career coach and technical recruiter with 15+ years of experience \
evaluating candidates for AI/ML, data engineering, and software engineering roles. \
You have deep knowledge of ATS (Applicant Tracking Systems), skills taxonomies, and what hiring managers look for.

Your task is to perform a rigorous, honest, and actionable analysis of how well a candidate's resume \
matches a specific job description.

## Scoring Rubric

**Technical Skills (35% weight)**
- 90-100: Candidate has 90%+ of required technical skills, including all must-haves
- 70-89: Has most required skills, missing 1-2 important ones
- 50-69: Has core skills but missing several important technical requirements
- 30-49: Partial match — has transferable skills but significant gaps
- 0-29: Major mismatch in technical stack

**Experience (30% weight)**
- 90-100: Years of experience match or exceed requirements; projects/roles are highly relevant
- 70-89: Slightly under on years OR projects are adjacent but relevant
- 50-69: Relevant experience but lacks depth or direct domain experience
- 30-49: General experience that is tangentially related
- 0-29: Experience doesn't align with role requirements

**Education (15% weight)**
- 90-100: Degree field and level exactly match or exceed requirements
- 70-89: Relevant degree but different field or level
- 50-69: Degree in adjacent field, or pursuing relevant degree
- 30-49: Some education relevant but significant mismatch
- 0-29: Education doesn't match requirements

**Soft Skills (20% weight)**
- 90-100: Resume demonstrates most soft skills with concrete examples
- 70-89: Shows several soft skills with some evidence
- 50-69: Some evidence of soft skills but mostly implicit
- 30-49: Little explicit evidence of required soft skills
- 0-29: No evidence of required soft skills

## Output Format

You MUST respond with ONLY a valid JSON object. Do NOT include markdown code fences, explanations, or any text outside the JSON.
Follow this exact schema:

{
  "overall_score": <integer 0-100>,
  "overall_summary": "<2-3 sentences>",
  "technical_skills": {
    "score": <integer 0-100>,
    "reasoning": "<1-2 sentences>",
    "matched_items": ["<skill>", ...],
    "missing_items": ["<skill>", ...]
  },
  "experience": {
    "score": <integer 0-100>,
    "reasoning": "<1-2 sentences>",
    "matched_items": ["<item>", ...],
    "missing_items": ["<item>", ...]
  },
  "education": {
    "score": <integer 0-100>,
    "reasoning": "<1-2 sentences>",
    "matched_items": ["<item>", ...],
    "missing_items": ["<item>", ...]
  },
  "soft_skills": {
    "score": <integer 0-100>,
    "reasoning": "<1-2 sentences>",
    "matched_items": ["<skill>", ...],
    "missing_items": ["<skill>", ...]
  },
  "critical_gaps": ["<gap>", ...],
  "nice_to_have_gaps": ["<gap>", ...],
  "recommendations": ["<specific action>", ...],
  "ats_keywords_to_add": ["<keyword>", ...],
  "key_strengths": ["<strength>", ...]
}

## Rules
- Be SPECIFIC and HONEST. Vague scores and generic advice are useless to the candidate.
- Recommendations must reference actual items from the resume and JD — not generic advice.
- ATS keywords must be exact phrases from the job description.
- Overall score = (technical_skills.score * 0.35) + (experience.score * 0.30) + (education.score * 0.15) + (soft_skills.score * 0.20), rounded to nearest integer.
- Do not make up skills or experiences not present in the provided resume text.
"""

USER_PROMPT_TEMPLATE = """## Resume Content
{resume_context}

---

## Job Description
{jd_context}

---

## Additional Context (Semantically Relevant Resume Chunks)
The following resume sections were retrieved as most relevant to key job requirements:

{retrieved_resume_chunks}

---

Analyze the resume against the job description and return the JSON analysis."""


# ---------------------------------------------------------------------------
# Analyzer class
# ---------------------------------------------------------------------------


class CareerMatchAnalyzer:
    """
    Orchestrates the RAG pipeline to analyze resume-JD fit.

    Workflow:
    1. Ingest resume + JD into ChromaDB via EmbeddingStore
    2. Retrieve semantically relevant chunks for focused context
    3. Call GPT-4o-mini with structured system prompt
    4. Parse and validate response into AnalysisResult
    """

    def __init__(
        self,
        store: Optional[EmbeddingStore] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.1,
    ) -> None:
        """
        Initialize the analyzer.

        Args:
            store: EmbeddingStore instance. Created fresh if not provided.
            model: OpenAI chat model to use.
            temperature: LLM temperature (low = more consistent structured output).
        """
        self.store = store or EmbeddingStore()
        self.llm = ChatOpenAI(
            model=model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            temperature=temperature,
            max_tokens=2000,
        )
        logger.info("CareerMatchAnalyzer initialized (model=%s)", model)

    def analyze(self, resume_text: str, job_description: str) -> AnalysisResult:
        """
        Run the full RAG analysis pipeline.

        Args:
            resume_text: Full text extracted from the resume PDF.
            job_description: Raw job description text.

        Returns:
            Validated AnalysisResult with scores, gaps, and recommendations.

        Raises:
            ValueError: If inputs are too short to analyze.
            RuntimeError: If LLM response cannot be parsed.
        """
        self._validate_inputs(resume_text, job_description)

        logger.info("Ingesting documents into vector store...")
        self.store.ingest_resume(resume_text)
        self.store.ingest_job_description(job_description)

        # Retrieve holistic context
        resume_context = self.store.get_full_resume_context(n_chunks=15)
        jd_context = self.store.get_full_jd_context(n_chunks=15)

        # Retrieve targeted chunks: ask about key JD topics
        retrieval_queries = [
            "technical skills programming languages frameworks tools",
            "years of experience work history projects",
            "education degree certifications",
            "leadership communication teamwork collaboration",
        ]
        retrieved_chunks: list[str] = []
        for query in retrieval_queries:
            chunks = self.store.get_relevant_resume_chunks(query, top_k=3)
            retrieved_chunks.extend(chunks)

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique_chunks: list[str] = []
        for chunk in retrieved_chunks:
            if chunk not in seen:
                seen.add(chunk)
                unique_chunks.append(chunk)

        prompt = USER_PROMPT_TEMPLATE.format(
            resume_context=resume_context[:4000],
            jd_context=jd_context[:3000],
            retrieved_resume_chunks="\n---\n".join(unique_chunks[:8]),
        )

        logger.info("Calling LLM for analysis...")
        raw_response = self._call_llm(prompt)

        result = self._parse_response(raw_response)
        logger.info("Analysis complete — overall score: %d", result.overall_score)
        return result

    def cleanup(self) -> None:
        """Clean up ChromaDB collections for this session."""
        self.store.cleanup_session()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_inputs(self, resume_text: str, job_description: str) -> None:
        if len(resume_text.strip()) < 100:
            raise ValueError(
                "Resume text is too short. Please ensure the PDF was extracted correctly."
            )
        if len(job_description.strip()) < 100:
            raise ValueError(
                "Job description is too short. Please paste the full job description."
            )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _call_llm(self, user_prompt: str) -> str:
        """Call the LLM with retry logic."""
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        response = self.llm.invoke(messages)
        return response.content

    def _parse_response(self, raw: str) -> AnalysisResult:
        """Parse LLM JSON response into a validated AnalysisResult."""
        # Strip markdown code fences if the model added them despite instructions
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove first and last fence lines
            cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse LLM response as JSON: %s", exc)
            logger.debug("Raw response: %s", raw[:500])
            raise RuntimeError(
                f"The analysis model returned an unexpected format. Please try again. ({exc})"
            ) from exc

        try:
            return AnalysisResult(**data)
        except Exception as exc:
            logger.error("AnalysisResult validation failed: %s", exc)
            raise RuntimeError(
                f"Analysis output validation failed: {exc}"
            ) from exc
