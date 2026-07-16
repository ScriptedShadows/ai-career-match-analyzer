"""
report_generator.py
-------------------
Generates a downloadable PDF report from an AnalysisResult.
Uses ReportLab for PDF creation.
"""

from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .analyzer import AnalysisResult


def score_to_color(score: int) -> colors.HexColor:
    """Map a 0-100 score to a traffic-light color."""
    if score >= 75:
        return colors.HexColor("#22c55e")  # green
    elif score >= 50:
        return colors.HexColor("#f59e0b")  # amber
    else:
        return colors.HexColor("#ef4444")  # red


def generate_pdf_report(result: AnalysisResult, job_title: str = "Target Role") -> bytes:
    """
    Generate a formatted PDF report from an AnalysisResult.

    Args:
        result: The structured analysis output.
        job_title: Optional job title to display on the report.

    Returns:
        PDF content as bytes (suitable for st.download_button).
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    story = []

    # ---- Custom styles ----
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=11,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=16,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#1e40af"),
        spaceBefore=14,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#334155"),
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=16,
        bulletIndent=8,
        spaceBefore=2,
    )

    # ---- Header ----
    story.append(Paragraph("AI Career Match Analyzer", title_style))
    story.append(Paragraph(f"Analysis Report for: <b>{job_title}</b>", subtitle_style))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}",
            ParagraphStyle("Date", parent=body_style, textColor=colors.HexColor("#94a3b8")),
        )
    )
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 12))

    # ---- Overall Score ----
    score_color = score_to_color(result.overall_score)
    score_data = [
        [
            Paragraph("Overall Match Score", heading_style),
            Paragraph(
                f'<font color="{score_color.hexval()}" size="26"><b>{result.overall_score}%</b></font>',
                ParagraphStyle("Score", parent=body_style, alignment=2, rightIndent=8),
            ),
        ]
    ]
    score_table = Table(score_data, colWidths=[3.8 * inch, 2.7 * inch])
    score_table.setStyle(
        TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
            ("ROUNDEDCORNERS", [6]),
            ("LEFTPADDING",  (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 16),
            ("TOPPADDING",   (0, 0), (-1, -1), 12),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 12),
        ])
    )
    story.append(score_table)
    story.append(Spacer(1, 8))
    story.append(Paragraph(result.overall_summary, body_style))
    story.append(Spacer(1, 12))

    # ---- Category Scores ----
    story.append(Paragraph("Category Breakdown", heading_style))
    categories = [
        ("Technical Skills (35%)", result.technical_skills),
        ("Experience (30%)", result.experience),
        ("Education (15%)", result.education),
        ("Soft Skills (20%)", result.soft_skills),
    ]
    cat_data = [["Category", "Score", "Notes"]]
    for cat_name, cat in categories:
        color = score_to_color(cat.score)
        cat_data.append([
            Paragraph(cat_name, body_style),
            Paragraph(
                f'<font color="{color.hexval()}"><b>{cat.score}%</b></font>',
                ParagraphStyle("CatScore", parent=body_style, alignment=1),
            ),
            Paragraph(cat.reasoning, body_style),
        ])
    cat_table = Table(cat_data, colWidths=[1.8 * inch, 0.9 * inch, 3.8 * inch])
    cat_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e40af")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 10),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(cat_table)
    story.append(Spacer(1, 12))

    # ---- Key Strengths ----
    story.append(Paragraph("✅ Key Strengths", heading_style))
    for strength in result.key_strengths:
        story.append(Paragraph(f"• {strength}", bullet_style))
    story.append(Spacer(1, 10))

    # ---- Critical Gaps ----
    story.append(Paragraph("🔴 Critical Gaps", heading_style))
    for gap in result.critical_gaps:
        story.append(Paragraph(f"• {gap}", bullet_style))
    if result.nice_to_have_gaps:
        story.append(Spacer(1, 6))
        story.append(Paragraph("🟡 Nice-to-Have Gaps", heading_style))
        for gap in result.nice_to_have_gaps:
            story.append(Paragraph(f"• {gap}", bullet_style))
    story.append(Spacer(1, 10))

    # ---- Recommendations ----
    story.append(Paragraph("💡 Actionable Recommendations", heading_style))
    for i, rec in enumerate(result.recommendations, 1):
        story.append(Paragraph(f"{i}. {rec}", bullet_style))
    story.append(Spacer(1, 10))

    # ---- ATS Keywords ----
    story.append(Paragraph("🔍 ATS Keywords to Add", heading_style))
    keyword_text = " · ".join(f"<b>{kw}</b>" for kw in result.ats_keywords_to_add)
    story.append(Paragraph(keyword_text, body_style))
    story.append(Spacer(1, 16))

    # ---- Footer ----
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#e2e8f0")))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "Generated by AI Career Match Analyzer | Powered by GPT-4o-mini + ChromaDB RAG",
            ParagraphStyle(
                "Footer",
                parent=body_style,
                fontSize=8,
                textColor=colors.HexColor("#94a3b8"),
                alignment=1,
            ),
        )
    )

    doc.build(story)
    return buffer.getvalue()
