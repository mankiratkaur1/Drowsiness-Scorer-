"""
report.py — Auto PDF session report generator using reportlab + matplotlib.
"""
from __future__ import annotations
import io
import os
import time
from datetime import datetime
from typing import List, Dict, Any, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER


def _safety_grade(avg_score: float) -> str:
    """Map average score to letter safety grade."""
    if avg_score >= 85: return "A"
    elif avg_score >= 70: return "B"
    elif avg_score >= 55: return "C"
    elif avg_score >= 40: return "D"
    return "F"


def _grade_color(grade: str) -> colors.HexColor:
    """Return reportlab colour for a safety grade."""
    mapping = {
        "A": colors.HexColor("#27ae60"),
        "B": colors.HexColor("#2ecc71"),
        "C": colors.HexColor("#f39c12"),
        "D": colors.HexColor("#e67e22"),
        "F": colors.HexColor("#e74c3c"),
    }
    return mapping.get(grade, colors.black)


def _make_score_graph(rows: List[Dict[str, Any]]) -> bytes:
    """Render a score-over-time graph and return PNG bytes."""
    if not rows:
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.text(0.5, 0.5, "No data collected", ha="center", va="center", transform=ax.transAxes)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()

    elapsed = [r["elapsed_seconds"] for r in rows]
    scores = [r["score"] for r in rows]
    microsleeps = [(r["elapsed_seconds"], r["score"]) for r in rows if r.get("microsleep")]
    phones = [(r["elapsed_seconds"], r["score"]) for r in rows if r.get("phone_detected")]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#16213e")
    ax.plot(elapsed, scores, color="#00d4ff", linewidth=1.5, zorder=3)
    ax.fill_between(elapsed, scores, 40, where=[s < 40 for s in scores],
                    alpha=0.4, color="#e74c3c", interpolate=True, label="Danger zone")
    ax.axhline(40, color="#e74c3c", linestyle="--", linewidth=1, alpha=0.7)
    ax.axhline(70, color="#27ae60", linestyle="--", linewidth=1, alpha=0.7)
    if microsleeps:
        mx, my = zip(*microsleeps)
        ax.scatter(mx, my, color="red", s=40, zorder=5, label="Microsleep", marker="o")
    if phones:
        px, py = zip(*phones)
        ax.scatter(px, py, color="orange", s=40, zorder=5, label="Phone detected", marker="^")
    ax.set_xlabel("Time (seconds)", color="white")
    ax.set_ylabel("Attention Score", color="white")
    ax.set_title("Attention Score Timeline", color="white", fontsize=13)
    ax.set_ylim(0, 105)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444")
    ax.legend(loc="lower right", facecolor="#1a1a2e", labelcolor="white")
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def _make_pie_chart(percentages: Dict[str, float]) -> bytes:
    """Render a distraction breakdown pie chart and return PNG bytes."""
    labels = list(percentages.keys())
    sizes = list(percentages.values())
    if sum(sizes) == 0:
        sizes = [1] * len(sizes)
    palette = ["#e74c3c", "#f39c12", "#9b59b6", "#3498db", "#2ecc71"]
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#16213e")
    wedges, texts, autotexts = ax.pie(
        sizes, labels=[l.replace("_", " ").title() for l in labels],
        autopct="%1.1f%%", colors=palette[:len(labels)], startangle=140,
    )
    for t in texts + autotexts:
        t.set_color("white")
    ax.set_title("Distraction Breakdown", color="white", fontsize=11)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def _recommendations(avg_score: float, microsleep_count: int, danger_minutes: float) -> List[str]:
    """Generate personalised recommendations based on session data."""
    recs = []
    if avg_score < 55:
        recs.append("Schedule adequate sleep (7-9 hours) before long drives.")
    if microsleep_count > 3:
        recs.append("Multiple microsleeps detected - take a 20-minute nap before continuing.")
    if danger_minutes > 5:
        recs.append(f"You spent {danger_minutes:.1f} minutes in the danger zone. Consider shorter driving intervals with breaks.")
    if avg_score >= 80:
        recs.append("Excellent session! Maintain consistent rest habits.")
    if not recs:
        recs.append("Overall performance was acceptable. Stay vigilant on long trips.")
    return recs


class ReportGenerator:
    """Generates a multi-page PDF session report."""

    def __init__(self, output_dir: str = "./outputs", driver_name: str = "Driver", session_start: float = 0.0) -> None:
        """Initialise report generator."""
        self.output_dir = output_dir
        self.driver_name = driver_name
        self.session_start = session_start if session_start else time.time()
        os.makedirs(output_dir, exist_ok=True)

    def generate(
        self,
        rows: List[Dict[str, Any]],
        distraction_percentages: Dict[str, float],
        microsleep_count: int,
        alerts_fired: int,
        avg_score: float,
        danger_minutes: float,
        peak_drowsy_time: Optional[str] = None,
    ) -> str:
        """Build and save the full PDF report. Returns path to saved PDF."""
        ts = datetime.fromtimestamp(self.session_start).strftime("%Y-%m-%d_%H-%M")
        filepath = os.path.join(self.output_dir, f"report_{ts}.pdf")

        doc = SimpleDocTemplate(filepath, pagesize=A4,
                                leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("ReportTitle", parent=styles["Title"], fontSize=22,
                                     textColor=colors.HexColor("#2c3e50"), spaceAfter=6)
        heading_style = ParagraphStyle("SectionHead", parent=styles["Heading2"], fontSize=14,
                                       textColor=colors.HexColor("#34495e"), spaceBefore=12, spaceAfter=4)
        body_style = styles["Normal"]

        session_duration_s = rows[-1].get("elapsed_seconds", len(rows)) if rows else 1
        minutes, seconds = divmod(int(session_duration_s), 60)
        hours, minutes = divmod(minutes, 60)
        duration_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        grade = _safety_grade(avg_score)
        grade_color = _grade_color(grade)

        story = []
        story.append(Paragraph("Driver Attention Session Report", title_style))
        story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#2980b9")))
        story.append(Spacer(1, 0.4*cm))

        date_str = datetime.fromtimestamp(self.session_start).strftime("%d %B %Y, %H:%M")
        summary_data = [
            ["Driver", self.driver_name],
            ["Date", date_str],
            ["Duration", duration_str],
            ["Safety Grade", grade],
            ["Average Score", f"{avg_score:.1f} / 100"],
            ["Total Microsleeps", str(microsleep_count)],
            ["Danger Minutes (score < 40)", f"{danger_minutes:.1f} min"],
            ["Alerts Fired", str(alerts_fired)],
            ["Peak Drowsiness Time", peak_drowsy_time or "N/A"],
        ]
        table = Table(summary_data, colWidths=[6*cm, 10*cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#ecf0f1")),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#2c3e50")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 11),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#f9f9f9")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TEXTCOLOR", (1, 3), (1, 3), grade_color),
            ("FONTNAME", (1, 3), (1, 3), "Helvetica-Bold"),
            ("FONTSIZE", (1, 3), (1, 3), 16),
        ]))
        story.append(table)
        story.append(Spacer(1, 0.5*cm))

        story.append(Paragraph("Score Timeline", heading_style))
        graph_bytes = _make_score_graph(rows)
        story.append(Image(io.BytesIO(graph_bytes), width=16*cm, height=6*cm))
        story.append(Spacer(1, 0.4*cm))

        story.append(Paragraph("Distraction Analysis", heading_style))
        pie_bytes = _make_pie_chart(distraction_percentages)
        story.append(Image(io.BytesIO(pie_bytes), width=10*cm, height=7*cm))
        story.append(Spacer(1, 0.4*cm))

        story.append(Paragraph("Recommendations", heading_style))
        for i, rec in enumerate(_recommendations(avg_score, microsleep_count, danger_minutes), 1):
            story.append(Paragraph(f"{i}. {rec}", body_style))
            story.append(Spacer(1, 0.15*cm))

        story.append(Spacer(1, 0.6*cm))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#bdc3c7")))
        story.append(Paragraph("Generated by Driver Micro-Drowsiness & Distraction Scorer",
            ParagraphStyle("Footer", parent=body_style, fontSize=8,
                           textColor=colors.grey, alignment=TA_CENTER)))
        doc.build(story)
        return filepath
