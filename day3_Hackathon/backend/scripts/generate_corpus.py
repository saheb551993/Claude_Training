"""Generate the synthetic sample corpus (PDF / DOCX / JSON / CSV) plus manifest.json.

Usage: python backend/scripts/generate_corpus.py [output_dir]
Default output: data/corpus. Safe to re-run (files are overwritten).
"""
import csv
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))

from corpus_content import ALL_DOCS  # noqa: E402
from docx import Document as DocxDocument  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

BANNER = "SYNTHETIC SAMPLE DOCUMENT - NOT REAL LEGAL TEXT. Section, rule and paragraph numbers are fictional."
MANIFEST_FIELDS = ["doc_id", "file", "title", "practice_area", "doc_type", "authority",
                   "issue_date", "effective_date", "amendment_type"]


def _meta_line(doc: dict) -> str:
    return (f"Document ID: {doc['doc_id']} | Issued by: {doc['authority']} | "
            f"Issue date: {doc['issue_date']} | Effective: {doc['effective_date']} | "
            f"Nature of change: {doc['amendment_type']}")


def render_pdf(doc: dict, path: Path) -> None:
    styles = getSampleStyleSheet()
    banner = ParagraphStyle("banner", parent=styles["BodyText"], textColor=colors.HexColor("#B00020"), fontSize=8)
    meta = ParagraphStyle("meta", parent=styles["BodyText"], fontSize=8, textColor=colors.HexColor("#444444"))
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=14)
    story = [Paragraph(escape(BANNER), banner), Spacer(1, 4),
             Paragraph(escape(doc["title"]), styles["Title"]), Paragraph(escape(_meta_line(doc)), meta), Spacer(1, 8)]
    for kind, content in doc["blocks"]:
        if kind == "h1":
            story.append(Paragraph(escape(content), styles["Heading2"]))
        elif kind == "p":
            story += [Paragraph(escape(content), body), Spacer(1, 4)]
        elif kind == "bullets":
            story.append(ListFlowable([ListItem(Paragraph(escape(b), body)) for b in content], bulletType="bullet"))
            story.append(Spacer(1, 4))
        elif kind == "table":
            cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11)
            data = [[Paragraph(escape(str(c)), cell) for c in row] for row in content]
            t = Table(data, repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8E8E8")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [t, Spacer(1, 6)]
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                      topMargin=18 * mm, bottomMargin=18 * mm, title=doc["title"]).build(story)


def render_docx(doc: dict, path: Path) -> None:
    d = DocxDocument()
    d.add_paragraph(BANNER)
    d.add_heading(doc["title"], level=0)
    d.add_paragraph(_meta_line(doc))
    for kind, content in doc["blocks"]:
        if kind == "h1":
            d.add_heading(content, level=1)
        elif kind == "p":
            d.add_paragraph(content)
        elif kind == "bullets":
            for b in content:
                d.add_paragraph(b, style="List Bullet")
        elif kind == "table":
            t = d.add_table(rows=len(content), cols=len(content[0]))
            t.style = "Table Grid"
            for i, row in enumerate(content):
                for j, val in enumerate(row):
                    t.cell(i, j).text = str(val)
    d.save(str(path))


def render_json(doc: dict, path: Path) -> None:
    payload = {"notice": BANNER, "title": doc["title"], "doc_id": doc["doc_id"], "records": doc["records"]}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def render_csv(doc: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(doc["header"])
        w.writerows(doc["rows"])


RENDERERS = {"pdf": render_pdf, "docx": render_docx, "json": render_json, "csv": render_csv}


def main(out_dir: Path) -> None:
    manifest = []
    for doc in ALL_DOCS:
        path = out_dir / doc["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        RENDERERS[doc["fmt"]](doc, path)
        manifest.append({k: doc[k] for k in MANIFEST_FIELDS} | {"synthetic": True})
        print(f"wrote {doc['file']}")
    (out_dir / "manifest.json").write_text(json.dumps({"notice": BANNER, "documents": manifest}, indent=2), encoding="utf-8")
    print(f"wrote manifest.json ({len(manifest)} documents)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "data" / "corpus")
