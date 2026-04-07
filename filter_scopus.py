"""
filter_scopus.py
Filters a Scopus CSV export to:
  - English language only (detected from abstract)
  - Published in the past 15 years (Year >= current_year - 15)
  - Publisher is ACM, Springer, IEEE, or Elsevier
  - Peer-reviewed document types only
"""

import csv
import sys
from datetime import date
from pathlib import Path

# ---------- configuration ----------
INPUT_FILE  = "scopus_initia_search_main.csv"
OUTPUT_FILE = "scopus_filtered.csv"

CURRENT_YEAR   = date.today().year
MIN_YEAR       = CURRENT_YEAR - 15          # e.g. 2011 when run in 2026

PEER_REVIEWED_TYPES = {
    "article", "review", "short survey", "letter", "conference paper",
}

ALLOWED_PUBLISHERS = {
    # ACM
    "association for computing machinery",
    "association for computing machinery, inc",
    # Springer (including legacy imprints)
    "springer",
    "springer international publishing",
    "springer nature",
    "springer netherlands",
    "springer new york llc",
    "springer science and business media b.v.",
    "springer science and business media deutschland gmbh",
    "springer verlag",
    "kluwer academic publishers",   # Springer imprint
    # IEEE
    "ieee computer society",
    "institute of electrical and electronics engineers inc.",
    # Elsevier
    "elsevier",
    "elsevier b.v.",
    "elsevier inc.",
    "elsevier ireland ltd",
    "elsevier ltd",
    "elsevier masson s.r.l.",
    "academic press",               # Elsevier imprint
    "academic press inc.",          # Elsevier imprint
}

# ---------- optional language detection ----------
try:
    from langdetect import detect, LangDetectException
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False
    print(
        "[WARNING] 'langdetect' not installed — language filter SKIPPED.\n"
        "          Install it with:  pip install langdetect\n"
    )

def is_english(text: str) -> bool:
    if not HAS_LANGDETECT:
        return True   # skip filter if library missing
    if not text or len(text.strip()) < 30:
        return True   # too short to detect; give benefit of the doubt
    try:
        return detect(text) == "en"
    except LangDetectException:
        return True

# ---------- main ----------
def main():
    src = Path(INPUT_FILE)
    if not src.exists():
        sys.exit(f"[ERROR] Input file not found: {INPUT_FILE}")

    kept, dropped = [], []
    reasons: dict[str, int] = {}

    with src.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames

        for row in reader:
            reject_reasons = []

            # 1. Year filter
            try:
                year = int(row.get("Year", 0) or 0)
            except ValueError:
                year = 0
            if year < MIN_YEAR:
                reject_reasons.append(f"year<{MIN_YEAR}")

            # 2. Publisher filter
            pub = (row.get("Publisher") or "").strip().lower()
            if pub not in ALLOWED_PUBLISHERS:
                reject_reasons.append("publisher")

            # 3. Peer-reviewed document type
            doc_type = (row.get("Document Type") or "").strip().lower()
            if doc_type not in PEER_REVIEWED_TYPES:
                reject_reasons.append("doc_type")

            # 4. English language (abstract-based)
            abstract = row.get("Abstract") or ""
            if not is_english(abstract):
                reject_reasons.append("non-english")

            if reject_reasons:
                dropped.append(row)
                for r in reject_reasons:
                    reasons[r] = reasons.get(r, 0) + 1
            else:
                kept.append(row)

    # Write filtered output
    out = Path(OUTPUT_FILE)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)

    # Summary
    total = len(kept) + len(dropped)
    print(f"Input : {total} records")
    print(f"Kept  : {len(kept)} records  →  {OUTPUT_FILE}")
    print(f"Dropped: {len(dropped)} records")
    print("\nDrop reasons (a record may have multiple):")
    for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
        label = {
            f"year<{MIN_YEAR}": f"Year before {MIN_YEAR}",
            "publisher":        "Publisher not in ACM/Springer/IEEE/Elsevier",
            "doc_type":         "Not a peer-reviewed document type",
            "non-english":      "Non-English abstract",
        }.get(reason, reason)
        print(f"  {label:45s}: {count}")

if __name__ == "__main__":
    main()
