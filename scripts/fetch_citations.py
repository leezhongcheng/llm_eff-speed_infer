#!/usr/bin/env python3
"""Fetch Semantic Scholar citation data for paper candidates with rate limiting."""
import json, urllib.request, time, sys

PAPERS = {
    # Priority 1 - Quantization
    "2210.17323": "GPTQ",
    "2306.00978": "AWQ",
    "2208.07339": "LLM.int8()",
    "2211.10438": "SmoothQuant",
    "2305.14314": "QLoRA",
    # Priority 2 - Quantization
    "2308.13137": "OmniQuant",
    "2402.17764": "BitNet b1.58",
    "2310.19102": "Atom",
    "2402.04396": "QuIP#",
    "2401.18079": "KVQuant",
    "2401.06118": "AQLM",
    "2404.00456": "QuaRot",
    # Priority 3 - Quantization
    "2402.02750": "KIVI",
    "2405.14256": "ZipCache",
    "2412.19509": "MBQ",
    "2504.18415": "BitNet v2",
    "2410.08119": "Q-VLM",
    "2505.20839": "FireQ",
    "2503.24358": "SQuat",
    # Speculative Decoding
    "2211.17192": "Leviathan 2023 (SpecDec)",
    "2302.01318": "Chen 2023 (SpecSamp)",
    "2404.19737": "Multi-token Prediction",
    "2305.09781": "SpecInfer",
    "2401.10774": "Medusa",
    "2401.07851": "Eagle",
    "2308.04623": "Staged SpecDec",
    "2402.12374": "Sequoia",
}

results = {}
success = 0
fail = 0

for arxiv_id, label in PAPERS.items():
    url = f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{arxiv_id}?fields=title,citationCount,influentialCitationCount,year"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'HermesSurvey/1.0'})
        with urllib.request.urlopen(req, timeout=15) as resp:
            d = json.loads(resp.read())
        results[arxiv_id] = {
            'label': label,
            'title': d.get('title', ''),
            'year': d.get('year', ''),
            'citations': d.get('citationCount', 0),
            'influential': d.get('influentialCitationCount', 0),
        }
        status = f"✅ {results[arxiv_id]['citations']:>5} cit"
        success += 1
    except Exception as e:
        results[arxiv_id] = {'label': label, 'error': str(e)}
        status = f"❌ {str(e)[:40]}"
        fail += 1
    
    print(f"[{success+fail:2d}/{len(PAPERS)}] {arxiv_id} {label:30s} {status}")
    sys.stdout.flush()
    time.sleep(3.2)  # Rate limit: ~1 req / 1s, using 3s to be safe

out_path = '/Users/lizhongcheng/workspace/llm_eff-speed_infer/wiki/raw/search_results/citation_data_v2.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nDone: {success} success, {fail} failed")
print(f"Saved to {out_path}")
