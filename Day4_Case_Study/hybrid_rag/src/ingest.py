"""Step 1: multi-format ingestion + PHI redaction."""
import csv, json, re, hashlib
from dataclasses import dataclass, field
from pathlib import Path

PHI = [
    (re.compile(r"\b\d{3}-?\d{2}-?\d{4}\b"), "[SSN]"),
    (re.compile(r"\bMRN[:# ]*\d{5,}\b", re.I), "[MRN]"),
    (re.compile(r"\b(member|policy|insurance|patient)[ \t]*(id|no\.?|number|#)[ \t:#]*(?=[A-Z0-9-]*\d)[A-Z0-9-]{5,}\b", re.I), "[ID]"),
    (re.compile(r"\b(dob|date of birth|born)[:\s]*\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b", re.I), "[DOB]"),
    # org mailboxes are public; match the domain exactly (not as a prefix of another domain)
    (re.compile(r"(?![\w.+-]+@examplehealth\.org(?![\w-]|\.\w))[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),
]
PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?!\d)")

@dataclass
class Document:
    id: str
    text: str
    source: str
    doc_type: str
    metadata: dict = field(default_factory=dict)
    images: list = field(default_factory=list)

def redact(text: str, strip_phone: bool = True) -> str:
    for pat, rep in PHI:
        text = pat.sub(rep, text)
    if strip_phone:
        text = PHONE.sub("[PHONE]", text)
    return text

def _id(source, extra=""):
    return hashlib.md5((source + extra).encode()).hexdigest()[:10]

def _doc(path, text, doc_type, **meta):
    meta.setdefault("audience", "patient")
    return Document(_id(str(path), text[:50]), redact(text), Path(path).name, doc_type, meta)

def load_text(p):  return [_doc(p, Path(p).read_text(), "policy" if "policy" in Path(p).name else "faq")]

def load_json(p):
    out = []
    for d in json.loads(Path(p).read_text()).get("drugs", []):
        doc = _doc(p, f"# {d['name'].title()}\n{d['info']}", "drug", drug=d["name"].lower())
        doc.metadata["relations"] = {"treats": d.get("treats", []),
                                     "contraindicated_with": [x.lower() for x in d.get("contraindicated_with", [])]}
        out.append(doc)
    return out

def load_csv(p):
    with open(p, newline="") as f:
        return [_doc(p, f"{r['question']}\n{r['answer']}", "faq") for r in csv.DictReader(f)]

def load_pdf(p):
    from pypdf import PdfReader
    return [_doc(p, "\n".join(pg.extract_text() or "" for pg in PdfReader(p).pages), "policy")]

def load_docx(p):
    import docx
    return [_doc(p, "\n".join(x.text for x in docx.Document(str(p)).paragraphs), "policy")]

def load_html(p):
    html = re.sub(r"(?is)<(script|style)\b.*?</\1>|<!--.*?-->", " ", Path(p).read_text())
    return [_doc(p, re.sub(r"<[^>]+>", " ", html), "faq")]

def load_image(p):
    d = Document(_id(str(p)), Path(p).stem.replace("_", " "), Path(p).name, "image", {}, [str(p)])
    return [d]

_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)
_BOILER = re.compile(r"^\s*(skip to|menu|search|share|print|follow us|cookie|privacy policy|terms of use|\[?back to top)", re.I)

def load_crawled(p):
    """Web page saved by tools/crawl_mcp.py. Untrusted text: cleaned, PII-scrubbed, cited by its URL."""
    raw = Path(p).read_text()
    m = _FRONT.match(raw); meta = {}
    if m:
        meta = dict(l.split(": ", 1) for l in m.group(1).splitlines() if ": " in l)
        raw = raw[m.end():]
    lines = [l for l in raw.splitlines() if not _BOILER.match(l)]
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", "\n".join(lines))   # keep link text, drop URLs
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    doc = _doc(p, text, "web", audience="public")
    doc.source = meta.get("source_url", Path(p).name)
    doc.metadata.update({"source_url": doc.source, "crawled_at": meta.get("crawled_at", "")})
    return [doc]

LOADERS = {".md": load_text, ".txt": load_text, ".json": load_json, ".csv": load_csv,
           ".pdf": load_pdf, ".docx": load_docx, ".html": load_html, ".png": load_image, ".jpg": load_image}

def ingest(data_dir) -> list[Document]:
    docs = []
    for p in sorted(Path(data_dir).iterdir()):
        fn = LOADERS.get(p.suffix.lower())
        if fn:
            docs += fn(p)
    crawled = Path(data_dir) / "crawled"
    for p in sorted(crawled.rglob("*.md")) if crawled.is_dir() else []:
        docs += load_crawled(p)
    return docs
