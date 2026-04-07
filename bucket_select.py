"""
bucket_select.py
Classifies the 65 core papers into methodological buckets, groups similar papers,
ranks within each bucket, and selects ~36 papers for the final SLR corpus.

Buckets
  A  2D Keypoint Detectors           target  4
  B  2D-to-3D Lifting — GCN          target  6
  C  2D-to-3D Lifting — Transformer  target  8
  D  Hybrid GCN-Transformer          target  6
  E  Body Mesh / SMPL                target  4
  F  Sports / Applied Systems        target  4
  G  Foundational / Benchmarks       target  4
  *  Uncategorised (manually review) target  0

Outputs
  scopus_bucketed.csv  — all 65 papers with bucket, similarity group,
                         within-bucket rank, bucket_priority_score, selected flag
  scopus_final36.csv   — only the selected ~36 papers
"""

import csv
import re
from pathlib import Path

INPUT_FILE     = "scopus_core.csv"
OUTPUT_ALL     = "scopus_bucketed.csv"
OUTPUT_FINAL   = "scopus_final36.csv"

# Papers to keep per bucket. Adjust if you want more/fewer from any bucket.
BUCKET_TARGETS = {
    "A": 4,   # 2D Keypoint Detectors
    "B": 6,   # GCN Lifting
    "C": 8,   # Transformer Lifting
    "D": 6,   # Hybrid GCN-Transformer
    "E": 4,   # SMPL / Body Mesh
    "F": 4,   # Sports / Applied
    "G": 4,   # Foundational / Benchmarks
}

# ---------------------------------------------------------------------------
# Bucket keyword rules (checked against title + abstract, lower-cased)
# Rules are evaluated IN ORDER — first match wins.
# ---------------------------------------------------------------------------

BUCKET_RULES = [
    # G  Foundational / Benchmarks  ─ early landmark papers and dataset papers
    ("G", [
        "dataset", "benchmark paper", "ground truth collection", "annotation tool",
        "lifting from the deep", "distance matrix regression",
        "convolutional 3d pose estimation from a single image",
        "simple yet effective baseline", "simple baseline",
    ]),
    # A  2D Keypoint Detectors  ─ papers whose PRIMARY output is 2D pose
    ("A", [
        "2d pose estimation", "2d keypoint detection", "2d human pose",
        "stacked hourglass", "hrnet", "vitpose", "heatmap-based detection",
        "bottom-up pose", "top-down pose detection",
    ]),
    # E  Body Mesh / SMPL  ─ papers recovering body shape via parametric model
    ("E", [
        "body mesh", "mesh recovery", "smpl", "smpl-x", "smplx",
        "parametric body", "body shape", "kama", "hemlets",
        "human mesh", "body reconstruction", "pose and shape",
    ]),
    # F  Sports / Applied Systems  ─ deployment context or sports domain
    ("F", [
        "sport", "athlete", "athletic", "driver", "driving",
        "human-computer", "human-robot", "iot", "real-time system",
        "egocentric", "production", "wearable", "adolescen",
        "biomechan", "gait analysis",
    ]),
    # B  GCN Lifting  ─ graph network WITHOUT transformer as primary contribution
    ("B", [
        "graph convolutional network", "graph convolution network",
        "graph convolutional", "gcn", "sem gcn", "sem-gcn",
        "graph network", "möbius graph", "mobius graph",
        "graph mlp", "graphmlp",
    ]),
    # D  Hybrid GCN-Transformer  ─ explicitly combines both
    ("D", [
        "graph.*transformer", "transformer.*graph",
        "gcn.*transformer", "transformer.*gcn",
        "graphformer", "gcnformer", "graph former",
        "motionagformer", "hogformer", "hopfir",
        "spgformer", "dgformer", "ampose",
        "interweaved graph",
    ]),
    # C  Transformer Lifting  ─ attention / transformer as primary architecture
    ("C", [
        "transformer", "attention mechanism", "self-attention",
        "poseformer", "mhformer", "mixste",
        "temporal encoder", "spatial encoder",
        "multi-hypothesis", "diffusion", "denoising diffusion",
        "frequency domain", "criss-cross attention",
        "convformer", "twinpose", "twinformer",
        "slowfastformer", "evopose", "posebert",
        "hourglass tokenizer",
    ]),
]

def classify_bucket(text: str) -> str:
    t = text.lower()
    for bucket, keywords in BUCKET_RULES:
        for kw in keywords:
            # Allow simple regex patterns (for "graph.*transformer" etc.)
            if re.search(r'\b' + kw + r'\b' if '.' not in kw else kw, t):
                return bucket
    return "*"  # uncategorised

# ---------------------------------------------------------------------------
# Similarity groups  ─ papers with very similar contributions
# A paper can belong to only one group (first match wins).
# Groups help you pick ONE representative from a cluster.
# ---------------------------------------------------------------------------

SIMILARITY_GROUPS = [
    ("SG-MultiHyp",   ["multi-hypothesis", "mhformer", "emhiformer", "diffusion-based pose refinement"]),
    ("SG-PoseFormer",  ["poseformer", "mixste", "spatial and temporal transformer",
                        "spatio-temporal criss-cross"]),
    ("SG-GCN-Topo",    ["topology", "conditional directed graph", "sem gcn", "human topology",
                         "relation-balanced graph", "möbius graph", "mobius graph"]),
    ("SG-GCN-Scale",   ["multi-scale", "mpa-gnet", "pva-gcn", "fmr-gnet", "gla-gcn",
                         "global-local", "graphmlp", "pyramid"]),
    ("SG-HybridArch",  ["motionagformer", "hogformer", "hopfir", "spgformer", "dgformer",
                        "interweaved graph", "ampose", "htnet"]),
    ("SG-SMPL-Mesh",   ["smpl", "body mesh", "mesh recovery", "pose and shape", "kama",
                        "hemlets", "biomechan", "biologically"]),
    ("SG-Diffusion",   ["diffusion", "denoising diffusion", "idiffpose", "diffupose"]),
    ("SG-Uncertainty", ["uncertainty", "probabilistic", "distribution"]),
    ("SG-Sports",      ["sport", "athlete", "driver", "driving", "adolescen", "iot"]),
    ("SG-Video",       ["video", "temporal", "motion guided", "sequence", "frame"]),
    ("SG-Foundation",  ["lifting from the deep", "distance matrix", "convolutional 3d pose",
                        "self-supervised"]),
]

def assign_similarity_group(text: str) -> str:
    t = text.lower()
    for group, keywords in SIMILARITY_GROUPS:
        for kw in keywords:
            if kw in t:
                return group
    return "SG-Other"

# ---------------------------------------------------------------------------
# Priority score within a bucket
# Higher = more likely to be selected.
# ---------------------------------------------------------------------------

def bucket_priority(row: dict) -> float:
    try:
        year = int(row.get("Year") or 0)
    except ValueError:
        year = 0
    try:
        cited = int(row.get("Cited by") or 0)
    except ValueError:
        cited = 0

    top_venue  = int(row.get("top_venue") or 0)
    rel_score  = int(row.get("relevance_score") or 0)

    # Normalise citations by tier so recent papers aren't unfairly penalised
    tier = row.get("citation_tier", "emerging")
    if tier == "foundational":
        cite_score = min(cited / 500, 1.0) * 40
    elif tier == "recent":
        cite_score = min(cited / 200, 1.0) * 30
    else:  # emerging
        cite_score = min(cited / 50, 1.0) * 20

    return cite_score + top_venue * 15 + rel_score * 5

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    src = Path(INPUT_FILE)
    if not src.exists():
        raise FileNotFoundError(f"Not found: {INPUT_FILE}")

    with src.open(encoding="utf-8-sig") as f:
        fieldnames = list(csv.DictReader(f).fieldnames)

    rows = []
    with src.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            text = f"{row.get('Title','')} {row.get('Abstract','')}"
            row["bucket"]           = classify_bucket(text)
            row["similarity_group"] = assign_similarity_group(text.lower())
            row["priority_score"]   = round(bucket_priority(row), 2)
            rows.append(row)

    # Sort within each bucket by priority descending
    buckets: dict[str, list] = {}
    for row in rows:
        b = row["bucket"]
        buckets.setdefault(b, []).append(row)
    for b in buckets:
        buckets[b].sort(key=lambda r: -r["priority_score"])

    # Assign within-bucket rank and selected flag
    selected_count = 0
    for b, papers in buckets.items():
        target = BUCKET_TARGETS.get(b, 0)
        for rank, paper in enumerate(papers, 1):
            paper["bucket_rank"] = rank
            # Prefer diversity: pick at most 1 per similarity group
            # among the top selections
            paper["selected"] = 0

        # Greedy selection: pick top-ranked papers.
        # Allow max 2 papers per similarity group so large groups don't lose
        # important variants, but still prevent a single group dominating a bucket.
        sg_count: dict[str, int] = {}
        SG_MAX = 3
        selected_in_bucket = 0
        for paper in papers:
            if selected_in_bucket >= target:
                break
            sg = paper["similarity_group"]
            if sg_count.get(sg, 0) >= SG_MAX and sg != "SG-Other":
                paper["selected"] = 0
                continue
            paper["selected"] = 1
            sg_count[sg] = sg_count.get(sg, 0) + 1
            selected_in_bucket += 1
            selected_count += 1

    bucket_labels = {
        "A": "A – 2D Keypoint Detectors",
        "B": "B – 2D-to-3D Lifting (GCN)",
        "C": "C – 2D-to-3D Lifting (Transformer)",
        "D": "D – Hybrid GCN-Transformer",
        "E": "E – Body Mesh / SMPL",
        "F": "F – Sports / Applied Systems",
        "G": "G – Foundational / Benchmarks",
        "*": "* – Uncategorised",
    }

    # Add human-readable label columns and selection status label to every row
    for row in rows:
        row["bucket_label"]   = bucket_labels.get(row["bucket"], row["bucket"])
        row["selection_status"] = "SELECTED" if row["selected"] == 1 else "skipped – similar paper chosen"

    # Sort: bucket → similarity group → rank (groups papers together visually)
    all_rows = [p for papers in buckets.values() for p in papers]
    all_rows.sort(key=lambda r: (r["bucket"], r["similarity_group"], r["bucket_rank"]))

    # Put the most useful columns first for easy reading in a spreadsheet
    front_cols = [
        "selection_status", "bucket_label", "similarity_group",
        "bucket_rank", "priority_score",
        "Title", "Year", "Cited by", "Source title", "Publisher",
        "flag_benchmark", "flag_lifting", "flag_smpl", "relevance_score",
        "citation_tier", "top_venue", "DOI",
    ]
    # Remaining columns (abstract, authors, etc.) go after
    remaining = [c for c in fieldnames + ["bucket", "bucket_label", "similarity_group",
                                           "priority_score", "bucket_rank", "selected",
                                           "selection_status"]
                 if c not in front_cols]
    out_cols = front_cols + remaining

    # Write full bucketed file (all 65, sorted by group)
    with Path(OUTPUT_ALL).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_cols)
        writer.writeheader()
        writer.writerows(all_rows)

    # Write final selected papers only (sorted by bucket then rank)
    final = [r for r in all_rows if r["selected"] == 1]
    final.sort(key=lambda r: (r["bucket"], r["bucket_rank"]))
    with Path(OUTPUT_FINAL).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_cols)
        writer.writeheader()
        writer.writerows(final)

    # ---- Summary ----
    print(f"Input  : {len(rows)} core papers")
    print(f"Output : {selected_count} selected  →  {OUTPUT_FINAL}")
    print(f"         {len(rows)} annotated →  {OUTPUT_ALL}")
    print()
    print(f"{'Bkt':<4} {'Bucket Label':<35} {'Papers':>6}  {'Target':>6}  {'Selected':>8}  Top picks")
    print("-" * 100)

    for b in sorted(buckets.keys()):
        papers  = buckets[b]
        sel     = [p for p in papers if p["selected"] == 1]
        target  = BUCKET_TARGETS.get(b, 0)
        label   = bucket_labels.get(b, b).split(" – ", 1)[-1]
        top_titles = "; ".join(p["Title"][:45] for p in sel[:2])
        print(f"  {b:<3} {label:<35} {len(papers):>6}  {target:>6}  {len(sel):>8}  {top_titles}")

    print()
    print("Similarity groups — papers in the same group compete for one slot:")
    sg_map: dict[str, list] = {}
    for row in rows:
        sg_map.setdefault(row["similarity_group"], []).append(row)
    for sg, papers in sorted(sg_map.items()):
        if len(papers) < 2:
            continue
        sel_marker = lambda p: "[SELECTED]" if p["selected"] else "[ skipped]"
        print(f"\n  {sg} ({len(papers)} papers):")
        for p in sorted(papers, key=lambda x: -x["priority_score"]):
            print(f"    {sel_marker(p)} cites={p['Cited by']:>5}  {p['Title'][:70]}")

if __name__ == "__main__":
    main()
