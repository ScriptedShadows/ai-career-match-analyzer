"""
tests/test_analyzer.py
-----------------------
Unit tests for the CareerMatchAnalyzer using mocks to avoid real API calls.
"""

import json

import pytest
from unittest.mock import MagicMock, patch

from src.analyzer import AnalysisResult, CareerMatchAnalyzer


MOCK_RESULT_JSON = {
    "overall_score": 72,
    "overall_summary": "Strong technical background with relevant Python and ML experience. Gaps in cloud infrastructure and MLOps tooling.",
    "technical_skills": {
        "score": 78,
        "reasoning": "Candidate has Python, SQL, and OpenAI API experience matching requirements.",
        "matched_items": ["Python", "SQL", "OpenAI API"],
        "missing_items": ["Kubernetes", "Terraform"],
    },
    "experience": {
        "score": 65,
        "reasoning": "Has 1 year of relevant experience; JD requests 3+ years.",
        "matched_items": ["Data pipeline development", "ML model deployment"],
        "missing_items": ["Production ML systems at scale", "3+ years experience"],
    },
    "education": {
        "score": 90,
        "reasoning": "MS Information Systems is highly relevant to this AI Engineer role.",
        "matched_items": ["MS degree", "Information Systems"],
        "missing_items": [],
    },
    "soft_skills": {
        "score": 60,
        "reasoning": "Limited explicit evidence of cross-functional collaboration.",
        "matched_items": ["Problem-solving"],
        "missing_items": ["Cross-functional leadership", "Communication examples"],
    },
    "critical_gaps": [
        "No experience with Kubernetes or container orchestration",
        "Missing MLOps tooling (MLflow, Weights & Biases)",
    ],
    "nice_to_have_gaps": ["AWS/GCP certifications"],
    "recommendations": [
        "Add a project using MLflow for experiment tracking to address MLOps gap",
        "Obtain AWS Cloud Practitioner certification to demonstrate cloud knowledge",
    ],
    "ats_keywords_to_add": ["machine learning pipeline", "MLOps", "Kubernetes", "model deployment"],
    "key_strengths": [
        "Strong Python and SQL foundation directly matches JD requirements",
        "MS in Information Systems from UMD shows relevant academic background",
    ],
}


@pytest.fixture
def mock_store():
    store = MagicMock()
    store.ingest_resume.return_value = 10
    store.ingest_job_description.return_value = 8
    store.get_full_resume_context.return_value = "Mock resume context"
    store.get_full_jd_context.return_value = "Mock JD context"
    store.get_relevant_resume_chunks.return_value = ["Mock chunk 1", "Mock chunk 2"]
    return store


@pytest.fixture
def mock_llm_response():
    response = MagicMock()
    response.content = json.dumps(MOCK_RESULT_JSON)
    return response


class TestCareerMatchAnalyzer:
    def test_analyze_returns_result(self, mock_store, mock_llm_response):
        with patch("src.analyzer.ChatOpenAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_llm_response
            analyzer = CareerMatchAnalyzer(store=mock_store)
            result = analyzer.analyze(
                resume_text="Python developer with 2 years experience in data pipelines and ML projects. " * 10,
                job_description="AI Engineer needed with Python, SQL, and cloud experience. " * 10,
            )

        assert isinstance(result, AnalysisResult)
        assert result.overall_score == 72
        assert len(result.recommendations) == 2
        assert "MLOps" in result.ats_keywords_to_add

    def test_analyze_raises_on_short_resume(self, mock_store):
        with patch("src.analyzer.ChatOpenAI"):
            analyzer = CareerMatchAnalyzer(store=mock_store)
            with pytest.raises(ValueError, match="Resume text is too short"):
                analyzer.analyze("short", "Valid job description " * 20)

    def test_analyze_raises_on_short_jd(self, mock_store):
        with patch("src.analyzer.ChatOpenAI"):
            analyzer = CareerMatchAnalyzer(store=mock_store)
            with pytest.raises(ValueError, match="Job description is too short"):
                analyzer.analyze("Valid resume text " * 20, "short")

    def test_parse_response_handles_markdown_fences(self, mock_store):
        with patch("src.analyzer.ChatOpenAI") as MockLLM:
            fenced_response = MagicMock()
            fenced_response.content = f"```json\n{json.dumps(MOCK_RESULT_JSON)}\n```"
            MockLLM.return_value.invoke.return_value = fenced_response
            analyzer = CareerMatchAnalyzer(store=mock_store)
            result = analyzer.analyze(
                "Python developer with experience " * 10,
                "Looking for AI engineer " * 10,
            )
        assert result.overall_score == 72
