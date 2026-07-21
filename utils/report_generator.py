"""
report_generator.py
--------------------
Generates a downloadable PDF summary report (energy usage, predictions,
anomalies, recommendations) for the Reports page of the dashboard.
"""

import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, ListFlowable, ListItem
)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="ReportTitle", fontSize=18, leading=22, spaceAfter=10,
                           textColor=colors.HexColor("#0b3d91"), fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="ReportHeading", fontSize=13, leading=16, spaceBefore=12,
                           spaceAfter=6, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="ReportBody", fontSize=10.5, leading=15, spaceAfter=6))


def generate_report_pdf(summary_stats, prediction_metrics, anomaly_metrics, recommendations):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
                             leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)
    story = []

    story.append(Paragraph("Building Energy Efficiency — Summary Report", styles["ReportTitle"]))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["ReportBody"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Consumption Summary", styles["ReportHeading"]))
    table_data = [["Metric", "Value"]] + [[k, str(v)] for k, v in summary_stats.items()]
    t = Table(table_data, colWidths=[8*cm, 6*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d91")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fc")]),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))

    story.append(Paragraph("2. Prediction Model Performance (Random Forest)", styles["ReportHeading"]))
    pm_data = [["Metric", "Value"]] + [[k, str(v)] for k, v in prediction_metrics.items()]
    t2 = Table(pm_data, colWidths=[8*cm, 6*cm])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d91")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fc")]),
    ]))
    story.append(t2)
    story.append(Spacer(1, 10))

    story.append(Paragraph("3. Anomaly Detection Performance (Isolation Forest)", styles["ReportHeading"]))
    am_data = [["Metric", "Value"]] + [[k, str(v)] for k, v in anomaly_metrics.items()]
    t3 = Table(am_data, colWidths=[8*cm, 6*cm])
    t3.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d91")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fc")]),
    ]))
    story.append(t3)
    story.append(Spacer(1, 10))

    story.append(Paragraph("4. Recommendations", styles["ReportHeading"]))
    story.append(ListFlowable(
        [ListItem(Paragraph(r, styles["ReportBody"])) for r in recommendations],
        bulletType="bullet"
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer
