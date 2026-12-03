"""Write data/corpus/synthetic/manifest.json (SHA-256 per file + corpus hash). Usage: python scripts/make_manifest.py"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus" / "synthetic"


def build() -> dict:
    files = {}
    for p in sorted(CORPUS.rglob("*.md")):
        files[p.relative_to(CORPUS).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    corpus_hash = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"version": "1.0.0", "synthetic": True, "files": files, "corpus_hash": corpus_hash}


if __name__ == "__main__":
    m = build()
    (CORPUS / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(m['files'])} files, corpus_hash={m['corpus_hash'][:16]}...")
