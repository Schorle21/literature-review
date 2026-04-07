"""
refine_scopus.py
Filters scopus_filtered.csv down to CORE READS for a systematic literature review
on monocular 3D human pose estimation for sports analytics.

Outputs:
  scopus_core.csv     — final core papers (relevance_score >= 2)
  scopus_excluded.csv — every excluded paper with a human-readable SLR reason

Exclusion criteria applied (in order):
  EC1. Specialized sensors  (Kinect, LiDAR, ToF, NIR, RGB-D)
       Rationale: Research scope is limited to standard monocular RGB webcam footage.
                  Depth/IR sensors are incompatible with the target deployment context.

  EC2. Multi-view / stereo setups
       Rationale: The review focuses on single-camera monocular methods only.
                  Multi-view approaches require infrastructure not available in sports venues.

  EC3. Clinical / medical focus
       Rationale: Clinical applications (surgery, orthopaedics, rehabilitation) prioritise
                  clinical precision under controlled conditions, not the real-time,
                  dynamic-environment requirements of sports performance analysis.

  EC4. Irrelevant subject (hand/face/animal pose)
       Rationale: The review targets whole-body human pose estimation. Studies whose
                  primary contribution is isolated hand, facial, or animal pose estimation
                  are outside scope (unless the method is embedded in a full-body system).

  EC5. Citation quality gate
       Rationale: Low-citation papers are proxies for limited community validation.
       - Foundational (2010–2018): must have > 50 citations
       - Recent       (2019–2022): must have > 20 citations
       - Emerging     (2023–present): >= 5 citations OR published at a top-tier venue
         (CVPR / ICCV / ECCV / NeurIPS / WACV / BMVC / ACM-MM / ICLR / AAAI / 3DV)

  EC6. Insufficient topical relevance (relevance_score < 2)
       Rationale: Papers are scored 0–3 on three domain-specific signals (see below).
                  A score of 0 or 1 indicates the paper does not sufficiently address
                  the core pipeline components of this review and is excluded as
                  tangentially related.

Relevance scoring (three binary flags, max score = 3):
  flag_benchmark  (+1) — evaluates on Human3.6M or MPI-INF-3DHP, the canonical
                         benchmarks for monocular 3D pose estimation.
  flag_lifting    (+1) — addresses the 2D-to-3D lifting paradigm, GCNs, or
                         Transformers used for coordinate/pose conversion —
                         the dominant architectural trend in the field.
  flag_smpl       (+1) — uses the SMPL parametric body model, identified as a
                         key methodological trend for body shape representation.

  Score 3 → directly addresses all three core topics (benchmark + lifting + SMPL)
  Score 2 → addresses two of three core topics  → CORE READ (included)
  Score 1 → tangentially related to one topic   → excluded (EC6)
  Score 0 → no signal on any core topic         → excluded (EC6)
"""

import csv
import re
from datetime import date
from pathlib import Path

INPUT_FILE   = "scopus_filtered.csv"
OUTPUT_KEPT  = "scopus_core.csv"
OUTPUT_EXCL  = "scopus_excluded.csv"

CORE_SCORE_THRESHOLD = 2   # EC6: must score >= this to be a core read

CURRENT_YEAR = date.today().year

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def contains_any(text: str, terms: list[str]) -> str | None:
    """Return the first matching term found (case-insensitive), or None."""
    text_lower = text.lower()
    for term in terms:
        pattern = re.compile(r'\b' + re.escape(term.lower()) + r'\b')
        if pattern.search(text_lower):
            return term
    return None

WHOLE_BODY_INDICATORS = [
    "whole-body", "whole body", "full-body", "full body",
    "human body", "human pose", "body pose", "skeleton",
]

def is_whole_body_context(text: str) -> bool:
    return contains_any(text, WHOLE_BODY_INDICATORS) is not None

# ---------------------------------------------------------------------------
# EXCLUSION RULE TERMS
# ---------------------------------------------------------------------------

SENSOR_TERMS = [
    "kinect", "lidar", "mmwave", "mm-wave",
    "time-of-flight", "time of flight",
    " tof ",
    "nir camera", "near-infrared", "depth sensor", "depth camera",
    "rgb-d", "rgbd",
]

MULTIVIEW_TERMS = [
    "multi-view", "multiview", "multi view",
    "stereo camera", "stereo vision", "stereo-based",
    "multiple cameras", "multiple camera",
    "multi-camera", "multicamera",
]

SOFT_EXCLUDE_TERMS = [
    "hand pose estimation", "hand pose",
    "facial expression recognition", "facial expression",
    "face pose", "facial pose",
    "animal pose", "animal body", "horse pose", "dog pose",
]

CLINICAL_TERMS = [
    "surgical", "surgery", "intraoperative",
    "rehabilitation", "rehab",
    "orthopedic", "orthopaedic",
    "clinical gait", "clinical assessment",
]

# ---------------------------------------------------------------------------
# CITATION QUALITY GATE
# ---------------------------------------------------------------------------

# Tier thresholds
FOUNDATIONAL_YEARS = (2010, 2018)   # year <= 2018  →  need > 50 cites
RECENT_YEARS       = (2019, 2022)   # 2019–2022     →  need > 20 cites
EMERGING_MIN_CITES = 5              # 2023+, not top venue → need >= 5 cites

# Top venue substrings (checked against Source title, case-insensitive)
TOP_VENUE_PATTERNS = [
    # CVPR
    "computer vision and pattern recognition",
    # ICCV
    "international conference on computer vision",
    # ECCV
    "european conference on computer vision",
    # NeurIPS / NIPS
    "neural information processing systems",
    "advances in neural information",
    # WACV
    "winter conference on applications of computer vision",
    # BMVC
    "british machine vision",
    # ACM Multimedia
    "acm international conference on multimedia",
    "acm multimedia",
    # ICLR
    "international conference on learning representations",
    # AAAI
    "aaai conference on artificial intelligence",
    # 3DV
    "international conference on 3d vision",
]

def is_top_venue(source_title: str) -> bool:
    s = source_title.lower()
    return any(pat in s for pat in TOP_VENUE_PATTERNS)

def citation_tier(year: int) -> str:
    if year <= FOUNDATIONAL_YEARS[1]:
        return "foundational"
    elif year <= RECENT_YEARS[1]:
        return "recent"
    else:
        return "emerging"

def passes_citation_gate(year: int, cited_by: int, source_title: str) -> tuple[bool, str]:
    """
    Returns (passes: bool, reason_if_fails: str).
    """
    tier = citation_tier(year)
    top  = is_top_venue(source_title)

    if tier == "foundational":
        if cited_by > 50:
            return True, ""
        return False, f"citation: foundational paper ({year}) with only {cited_by} citations (need >50)"

    elif tier == "recent":
        if cited_by > 20:
            return True, ""
        return False, f"citation: recent paper ({year}) with only {cited_by} citations (need >20)"

    else:  # emerging
        if top:
            return True, ""          # top venue waives citation requirement
        if cited_by >= EMERGING_MIN_CITES:
            return True, ""
        return False, f"citation: emerging paper ({year}) not in top venue and only {cited_by} citations (need ≥{EMERGING_MIN_CITES})"

# ---------------------------------------------------------------------------
# POSITIVE SIGNAL FLAGS
# ---------------------------------------------------------------------------

BENCHMARK_TERMS = ["human3.6m", "human 3.6m", "mpi-inf-3dhp", "mpiinf3dhp", "h36m"]
LIFTING_TERMS   = [
    "lifting", "2d-to-3d", "2d to 3d", "2d keypoint",
    "gcn", "graph convolutional", "transformer",
    "coordinate conversion", "depth estimation from 2d",
]
SMPL_TERMS      = ["smpl", "smpl-x", "smplx", "smpl+h", "parametric body model"]

# ---------------------------------------------------------------------------
# Per-row classification
# ---------------------------------------------------------------------------

def classify(row: dict) -> tuple[str | None, dict]:
    abstract = (row.get("Abstract") or "").strip()
    title    = (row.get("Title") or "").strip()
    combined = f"{title} {abstract}"
    source   = (row.get("Source title") or "").strip()

    try:
        year = int(row.get("Year") or 0)
    except ValueError:
        year = 0

    try:
        cited_by = int(row.get("Cited by") or 0)
    except ValueError:
        cited_by = 0

    exclude_reason = None

    # 1. Sensors
    match = contains_any(combined, SENSOR_TERMS)
    if match:
        exclude_reason = f"sensor: '{match}'"

    # 2. Multi-view
    if not exclude_reason:
        match = contains_any(combined, MULTIVIEW_TERMS)
        if match:
            exclude_reason = f"multi-view: '{match}'"

    # 3. Clinical
    if not exclude_reason:
        match = contains_any(combined, CLINICAL_TERMS)
        if match:
            exclude_reason = f"clinical: '{match}'"

    # 4. Irrelevant subjects (soft)
    if not exclude_reason:
        match = contains_any(combined, SOFT_EXCLUDE_TERMS)
        if match and not is_whole_body_context(combined):
            exclude_reason = f"irrelevant subject: '{match}'"

    # 5. Citation quality gate (only applied if not already excluded)
    if not exclude_reason and year > 0:
        passes, reason = passes_citation_gate(year, cited_by, source)
        if not passes:
            exclude_reason = reason

    # Positive flags (always computed, needed for EC6)
    top_venue = 1 if is_top_venue(source) else 0
    flags = {
        "flag_benchmark":  1 if contains_any(combined, BENCHMARK_TERMS) else 0,
        "flag_lifting":    1 if contains_any(combined, LIFTING_TERMS)   else 0,
        "flag_smpl":       1 if contains_any(combined, SMPL_TERMS)      else 0,
        "citation_tier":   citation_tier(year) if year else "unknown",
        "top_venue":       top_venue,
    }
    flags["relevance_score"] = (flags["flag_benchmark"] +
                                flags["flag_lifting"] +
                                flags["flag_smpl"])

    # 6. Topical relevance gate (EC6) — applied after all other filters
    if not exclude_reason:
        score = flags["relevance_score"]
        if score < CORE_SCORE_THRESHOLD:
            hit_flags = [k for k in ("flag_benchmark","flag_lifting","flag_smpl")
                         if flags[k]]
            if hit_flags:
                matched = ", ".join(hit_flags)
                exclude_reason = (f"EC6 – relevance score {score}/3 (only matched: {matched}); "
                                  f"paper does not sufficiently address ≥2 core pipeline topics")
            else:
                exclude_reason = ("EC6 – relevance score 0/3; abstract contains no signal "
                                  "for benchmark evaluation, 2D-to-3D lifting, or SMPL modelling")

    return exclude_reason, flags

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    src = Path(INPUT_FILE)
    if not src.exists():
        raise FileNotFoundError(f"Input not found: {INPUT_FILE}")

    with src.open(encoding="utf-8-sig") as f:
        fieldnames = list(csv.DictReader(f).fieldnames)

    extra_cols = [
        "flag_benchmark", "flag_lifting", "flag_smpl",
        "relevance_score", "citation_tier", "top_venue",
    ]

    kept, excluded = [], []
    reason_counts: dict[str, int] = {}

    with src.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            reason, flags = classify(row)
            row.update(flags)
            if reason:
                row["exclude_reason"] = reason
                excluded.append(row)
                key = reason.split(":")[0].strip()
                reason_counts[key] = reason_counts.get(key, 0) + 1
            else:
                kept.append(row)

    # Write kept
    with Path(OUTPUT_KEPT).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + extra_cols)
        writer.writeheader()
        writer.writerows(kept)

    # Write excluded
    with Path(OUTPUT_EXCL).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + extra_cols + ["exclude_reason"])
        writer.writeheader()
        writer.writerows(excluded)

    # ---- Summary ----
    total = len(kept) + len(excluded)
    print(f"Input   : {total} records  (from {INPUT_FILE})")
    print(f"Kept    : {len(kept)} records  →  {OUTPUT_KEPT}")
    print(f"Excluded: {len(excluded)} records  →  {OUTPUT_EXCL}")

    print("\nExclusion breakdown (SLR criteria):")
    label_map = {
        "sensor":            "EC1 – Specialized sensor (Kinect/LiDAR/ToF/NIR)",
        "multi-view":        "EC2 – Multi-view / stereo setup",
        "clinical":          "EC3 – Clinical/medical focus",
        "irrelevant subject":"EC4 – Irrelevant subject (hand/face/animal)",
        "citation":          "EC5 – Failed citation quality gate",
        "EC6":               "EC6 – Topical relevance score < 2/3",
    }
    for key, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"  {label_map.get(key, key):50s}: {count}")

    # Citation tier breakdown of kept papers
    print("\nKept papers by citation tier:")
    for tier in ["foundational", "recent", "emerging", "unknown"]:
        n = sum(1 for r in kept if r["citation_tier"] == tier)
        tv = sum(1 for r in kept if r["citation_tier"] == tier and r["top_venue"])
        print(f"  {tier:12s}: {n:4d}  (of which {tv} from top venues)")

    # Top venue count
    n_top = sum(1 for r in kept if r["top_venue"])
    print(f"\nFrom recognised top venues (CVPR/ICCV/ECCV/NeurIPS/WACV etc.): {n_top}")

    # Relevance score breakdown
    scores = [r["relevance_score"] for r in kept]
    print("\nRelevance score distribution (kept papers):")
    labels = {3: "High — all 3 flags", 2: "Medium — 2 flags",
              1: "Low — 1 flag",       0: "None — 0 flags"}
    for s in [3, 2, 1, 0]:
        print(f"  Score {s}  {labels[s]:25s}: {scores.count(s)}")

    print(f"\nFlag totals in kept papers (can overlap):")
    print(f"  flag_benchmark (Human3.6M / MPI-INF-3DHP)   : {sum(1 for r in kept if r['flag_benchmark'])}")
    print(f"  flag_lifting   (lifting / GCN / Transformer) : {sum(1 for r in kept if r['flag_lifting'])}")
    print(f"  flag_smpl      (SMPL parametric model)       : {sum(1 for r in kept if r['flag_smpl'])}")


if __name__ == "__main__":
    main()
