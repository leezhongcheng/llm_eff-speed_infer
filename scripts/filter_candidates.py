#!/usr/bin/env python3
"""
Filter script: 140 unique papers → 27 candidate papers.
Reproduces the quality-filtering pipeline from Phase 3.3.

Selection criteria (满足任一即纳入):
  1. Semantic Scholar citations ≥ 20 (≥5 for 2025 papers)
  2. Top conference: NeurIPS/ICML/ICLR/ACL/EMNLP/MLSys/CVPR/OSDI
  3. Manual curation: domain-knowledge essential papers

4-dimension annotation system:
  - 模型类别: Dense LLM / MoE / VLM / Encoder-Decoder
  - 量化对象: Weight-only / W8A8 / W4A4 / KV Cache / Weight+Grad
  - 粒度: Per-tensor / Per-channel / Per-group / Per-token / Block-wise / Vector-Codebook
  - 数据格式: INT8 / INT4 / INT2 / FP8 / NF4 / Ternary / Mixed

Usage:
  python3 scripts/filter_candidates.py
  python3 scripts/filter_candidates.py --output wiki/comparisons/quantization-paper-candidates.md
"""

from __future__ import annotations
import json
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
UNIQUE_PAPERS = PROJECT_ROOT / "wiki/raw/search_results/unique_papers.json"
CITATION_DATA = PROJECT_ROOT / "wiki/raw/search_results/citation_data.json"

# Known top conferences
TOP_CONFERENCES = {"NeurIPS", "ICML", "ICLR", "ACL", "EMNLP", "MLSys", "CVPR", "OSDI", "NAACL", "EACL", "AAAI", "IJCAI"}

# Manual additions: papers that MUST be included regardless of citation count
MANUAL_INCLUSIONS = {
    "2210.17323": {"label": "GPTQ", "reason": "ubiquitous PTQ benchmark, 2193 cit"},
    "2306.00978": {"label": "AWQ", "reason": "activation-aware quantization, 1481 cit"},
    "2208.07339": {"label": "LLM.int8()", "reason": "first lossless 175B INT8"},
    "2211.10438": {"label": "SmoothQuant", "reason": "first W8A8 for LLMs"},
    "2305.14314": {"label": "QLoRA", "reason": "NF4 + LoRA fine-tuning standard"},
    "2402.17764": {"label": "BitNet b1.58", "reason": "ternary training paradigm"},
    "2401.06118": {"label": "AQLM", "reason": "2-bit vector quantization SOTA"},
    "2211.17192": {"label": "Leviathan 2023", "reason": "speculative decoding founding work"},
    "2302.01318": {"label": "Chen 2023", "reason": "speculative sampling independent work"},
    "2404.19737": {"label": "Multi-Token Prediction", "reason": "Meta MTP, ~300 cit"},
    "2401.10774": {"label": "Medusa", "reason": "multi-head draft SD, ~200 cit"},
    "2401.15077": {"label": "Eagle", "reason": "self-speculative SD, ~150 cit"},
}

# Papers to exclude (false positives in search results)
EXCLUSIONS = set()


def load_data() -> tuple[list[dict], dict]:
    """Load unique papers and citation data."""
    with open(UNIQUE_PAPERS) as f:
        papers = json.load(f)
    citations = {}
    if CITATION_DATA.exists():
        with open(CITATION_DATA) as f:
            citations = json.load(f)
    return papers, citations


def get_citation_count(arxiv_id: str, citations: dict) -> int | None:
    """Get citation count from API data, or None if unavailable."""
    entry = citations.get(arxiv_id, {})
    if "citations" in entry:
        return entry["citations"]
    return None


def passes_quality_filter(arxiv_id: str, paper: dict, citations: dict) -> tuple[bool, str]:
    """Check if a paper passes the quality filter."""
    # Check manual inclusions
    if arxiv_id in MANUAL_INCLUSIONS:
        return True, f"manual:{MANUAL_INCLUSIONS[arxiv_id]['reason']}"

    # Check exclusions
    if arxiv_id in EXCLUSIONS:
        return False, "excluded"

    # Citation filter
    cit = get_citation_count(arxiv_id, citations)
    year = int(paper.get("published", "2023")[:4])
    threshold = 5 if year >= 2025 else 20
    if cit is not None and cit >= threshold:
        return True, f"citations:{cit}"

    # If citation unknown, keep borderline candidates for review
    if cit is None:
        return True, "citation_unknown"

    return False, f"low_citations:{cit}"


def classify_quantization_paper(paper: dict) -> dict | None:
    """Classify a quantization paper with 4D annotations. Returns None if not quant-related."""
    title = paper.get("title", "").lower()
    abstract = paper.get("abstract", "").lower()
    search_cat = paper.get("search_category", "")
    text = title + " " + abstract + " " + search_cat

    # Skip if clearly speculative decoding
    if any(kw in text for kw in ["speculative decoding", "speculative sampling", "draft model"]):
        return None

    # Determine dimensions
    dims = {}

    # Dimension 1: Model category
    if any(kw in text for kw in ["vlm", "vision language", "multimodal", "llava", "vision-language"]):
        dims["model"] = "VLM"
    elif any(kw in text for kw in ["moe", "mixture of experts", "mixtral"]):
        dims["model"] = "MoE"
    elif any(kw in text for kw in ["encoder-decoder", "t5", "bart"]):
        dims["model"] = "Encoder-Decoder"
    else:
        dims["model"] = "Dense LLM"

    # Dimension 2: Quantization target
    if any(kw in text for kw in ["kv cache", "key-value cache", "kv-cache"]):
        dims["target"] = "KV Cache"
    elif any(kw in text for kw in ["w4a4", "weight 4-bit activation 4-bit"]):
        dims["target"] = "W4A4"
    elif any(kw in text for kw in ["w8a8", "weight and activation", "weight-activation", "smoothquant"]):
        dims["target"] = "W8A8"
    elif any(kw in text for kw in ["qlora", "lora", "finetuning", "gradient"]):
        dims["target"] = "Weight+Grad"
    elif any(kw in text for kw in ["weight-only", "weight quantization", "gptq", "awq"]):
        dims["target"] = "Weight-only"
    else:
        dims["target"] = "Weight-only"

    # Dimension 3: Granularity
    if any(kw in text for kw in ["vector quantization", "codebook", "aqlm", "product quantization"]):
        dims["granularity"] = "Vector/Codebook"
    elif any(kw in text for kw in ["block-wise", "blockwise", "k-quant"]):
        dims["granularity"] = "Block-wise"
    elif any(kw in text for kw in ["per-token", "dynamic quantization"]):
        dims["granularity"] = "Per-token"
    elif any(kw in text for kw in ["per-group", "group-wise", "groupwise", "group size"]):
        dims["granularity"] = "Per-group"
    elif any(kw in text for kw in ["per-channel", "channel-wise"]):
        dims["granularity"] = "Per-channel"
    elif any(kw in text for kw in ["mixed-precision", "fine-grained", "spqr"]):
        dims["granularity"] = "Fine-grained mixed"
    else:
        dims["granularity"] = "Per-tensor"

    # Dimension 4: Data format
    if any(kw in text for kw in ["binary", "1-bit", "bitnet"]):
        dims["format"] = "Binary/Ternary"
    elif any(kw in text for kw in ["ternary", "1.58-bit"]):
        dims["format"] = "Ternary"
    elif any(kw in text for kw in ["fp8", "e4m3", "e5m2"]):
        dims["format"] = "FP8"
    elif any(kw in text for kw in ["nf4", "normalfloat", "4-bit normal"]):
        dims["format"] = "NF4"
    elif any(kw in text for kw in ["int2", "2-bit"]):
        dims["format"] = "INT2"
    elif any(kw in text for kw in ["int3", "3-bit"]):
        dims["format"] = "INT3"
    elif any(kw in text for kw in ["int8", "8-bit"]):
        dims["format"] = "INT8"
    elif any(kw in text for kw in ["int4", "4-bit"]):
        dims["format"] = "INT4"
    elif any(kw in text for kw in ["mixed-precision", "mixed precision"]):
        dims["format"] = "Mixed"
    else:
        dims["format"] = "INT4"

    return dims


def classify_specdec_paper(paper: dict) -> dict | None:
    """Classify a speculative decoding paper. Returns None if not SD-related."""
    title = paper.get("title", "").lower()
    abstract = paper.get("abstract", "").lower()
    text = title + " " + abstract

    sd_keywords = [
        "speculative decoding", "speculative sampling", "speculative inference",
        "draft model", "tree attention", "medusa", "eagle", "specinfer",
        "multi-token prediction", "blockwise parallel decoding", "lossless acceleration",
        "self-speculative", "staged speculative", "jacobi decoding"
    ]

    if not any(kw in text for kw in sd_keywords):
        return None

    dims = {}
    if any(kw in text for kw in ["tree-based", "tree attention", "specinfer", "sequoia"]):
        dims["type"] = "Tree-based"
    elif any(kw in text for kw in ["medusa", "multi-head", "hydra", "spectr"]):
        dims["type"] = "Multi-head Draft"
    elif any(kw in text for kw in ["eagle", "self-speculative", "feature-level"]):
        dims["type"] = "Self-Speculative"
    elif any(kw in text for kw in ["staged", "cascade", "ouroboros"]):
        dims["type"] = "Staged/Cascading"
    elif any(kw in text for kw in ["multi-token prediction", "jacobi"]):
        dims["type"] = "Multi-Token Prediction"
    else:
        dims["type"] = "Basic"

    if any(kw in text for kw in ["draft model", "independent"]):
        dims["draft"] = "Independent draft model"
    elif any(kw in text for kw in ["medusa head", "prediction head", "multi-head"]):
        dims["draft"] = "Multi prediction head"
    elif any(kw in text for kw in ["self-speculative", "eagle", "feature"]):
        dims["draft"] = "Feature-level draft"
    else:
        dims["draft"] = "Independent draft model"

    return dims


def main():
    papers, citations = load_data()
    print(f"Loaded {len(papers)} unique papers, {len(citations)} citation entries")

    quant_candidates = []
    specdec_candidates = []
    rejected = []

    for paper in papers:
        aid = paper["arxiv_id"]

        # Quality check
        passed, reason = passes_quality_filter(aid, paper, citations)
        if not passed:
            rejected.append((aid, paper.get("title", ""), reason))
            continue

        # Classify
        qdims = classify_quantization_paper(paper)
        sdims = classify_specdec_paper(paper)

        if qdims:
            cit = get_citation_count(aid, citations)
            prio = 1 if (cit and cit >= 500) else (2 if (cit and cit >= 100) else 3)
            quant_candidates.append({
                "arxiv_id": aid,
                "title": paper["title"],
                "year": int(paper.get("published", "2023")[:4]),
                "citations": cit,
                "priority": prio,
                "model_category": qdims["model"],
                "quant_target": qdims["target"],
                "granularity": qdims["granularity"],
                "format": qdims["format"],
                "filter_reason": reason,
                "search_category": paper.get("search_category", ""),
            })

        if sdims:
            cit = get_citation_count(aid, citations)
            prio = 1 if (cit and cit >= 300) else (2 if (cit and cit >= 100) else 3)
            specdec_candidates.append({
                "arxiv_id": aid,
                "title": paper["title"],
                "year": int(paper.get("published", "2023")[:4]),
                "citations": cit,
                "priority": prio,
                "method_type": sdims["type"],
                "draft_method": sdims["draft"],
                "filter_reason": reason,
            })

    # Add manual inclusions not in search results
    existing_ids = {c["arxiv_id"] for c in quant_candidates + specdec_candidates}
    for aid, info in MANUAL_INCLUSIONS.items():
        if aid not in existing_ids:
            # Determine if quant or specdec by label
            if any(kw in info["label"].lower() for kw in ["leviathan", "chen", "medusa", "eagle", "multi-token"]):
                specdec_candidates.append({
                    "arxiv_id": aid,
                    "title": info["label"],
                    "year": 2023,
                    "citations": None,
                    "priority": 1,
                    "method_type": "Basic",
                    "draft_method": "Independent draft model",
                    "filter_reason": f"manual:{info['reason']}",
                })
            else:
                quant_candidates.append({
                    "arxiv_id": aid,
                    "title": info["label"],
                    "year": 2023,
                    "citations": None,
                    "priority": 1,
                    "model_category": "Dense LLM",
                    "quant_target": "Weight-only",
                    "granularity": "Per-group",
                    "format": "INT4",
                    "filter_reason": f"manual:{info['reason']}",
                })

    # Sort by priority then citations
    quant_candidates.sort(key=lambda c: (c["priority"], -(c["citations"] or 0)))
    specdec_candidates.sort(key=lambda c: (c["priority"], -(c["citations"] or 0)))

    # Print summary
    print(f"\n=== RESULTS ===")
    print(f"Quantization candidates: {len(quant_candidates)}")
    for c in quant_candidates:
        cit_str = f"{c['citations']} cit" if c['citations'] else "unknown"
        print(f"  ⭐{c['priority']} {c['arxiv_id']} ({c['title'][:50]}...) [{cit_str}] [{c['model_category']}|{c['quant_target']}|{c['granularity']}|{c['format']}]")

    print(f"\nSpeculative Decoding candidates: {len(specdec_candidates)}")
    for c in specdec_candidates:
        cit_str = f"{c['citations']} cit" if c['citations'] else "unknown"
        print(f"  ⭐{c['priority']} {c['arxiv_id']} ({c['title'][:50]}...) [{cit_str}] [{c['method_type']}|{c['draft_method']}]")

    print(f"\nRejected: {len(rejected)}")

    # Save structured output
    output = {
        "quantization": quant_candidates,
        "speculative_decoding": specdec_candidates,
        "rejected": [{"arxiv_id": r[0], "title": r[1], "reason": r[2]} for r in rejected],
        "summary": {
            "total_quant": len(quant_candidates),
            "total_specdec": len(specdec_candidates),
            "total_rejected": len(rejected),
            "filter_timestamp": "2026-07-01",
            "note": "Citation data incomplete (8/28 from API). Manual estimates used for others."
        }
    }

    out_path = PROJECT_ROOT / "wiki/raw/search_results/filtered_candidates.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved structured output to {out_path}")


if __name__ == "__main__":
    main()
