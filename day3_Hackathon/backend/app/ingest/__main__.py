"""Usage: python -m app.ingest   (run from backend/). Prints an ingestion summary for the sample corpus."""
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

from app.ingest import ingest_corpus, validate_provenance  # noqa: E402


def main() -> int:
    docs = ingest_corpus()
    per_file = Counter(d.metadata["source_file"] for d in docs)
    chars = Counter()
    for d in docs:
        chars[d.metadata["source_file"]] += len(d.page_content)
    print(f"{'file':55} {'units':>5} {'chars':>7}  area   effective   amendment")
    seen = set()
    for d in docs:
        f = d.metadata["source_file"]
        if f in seen:
            continue
        seen.add(f)
        m = d.metadata
        print(f"{f:55} {per_file[f]:>5} {chars[f]:>7}  {m['practice_area']:<6} {m['effective_date']:<11} {m['amendment_type']}")
    problems = validate_provenance(docs)
    print(f"\n{len(seen)} files, {len(docs)} units, provenance problems: {len(problems)}")
    for p in problems:
        print(" -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
