"""Render Learning_Guide.md as a PDF. Install reportlab to run this script."""

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate


def build_guide(source: Path, target: Path) -> None:
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="GuideTitle", parent=styles["Title"], alignment=0,
        textColor=colors.HexColor("#20364a"), fontSize=21, leading=26,
        spaceAfter=14,
    ))
    styles.add(ParagraphStyle(
        name="GuideHeading", parent=styles["Heading2"],
        textColor=colors.HexColor("#20364a"), spaceBefore=9, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="GuideItem", parent=styles["BodyText"],
        leftIndent=13, firstLineIndent=-10, spaceAfter=6,
    ))

    story = []
    for line in source.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            style, line = "GuideTitle", line[2:]
        elif line.startswith("## "):
            style, line = "GuideHeading", line[3:]
        elif line.startswith("- "):
            style, line = "GuideItem", "- " + line[2:]
        else:
            style = "BodyText"
        story.append(Paragraph(escape(line.replace("`", "")), styles[style]))

    SimpleDocTemplate(
        str(target), pagesize=A4, title="Customer Churn Project Walkthrough",
        leftMargin=22 * mm, rightMargin=22 * mm,
        topMargin=20 * mm, bottomMargin=20 * mm,
    ).build(story)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_guide(root / "Learning_Guide.md", root / "Learning_Guide.pdf")
