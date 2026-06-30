#!/usr/bin/env python3
"""Batch paper search for LLM efficient inference survey.
Runs arxiv queries from the search matrix and saves structured results.
"""
import json, time, urllib.request, urllib.parse, xml.etree.ElementTree as ET, sys, os

NS = {'a': 'http://www.w3.org/2005/Atom'}
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'wiki', 'raw', 'search_results')
os.makedirs(RESULTS_DIR, exist_ok=True)

QUERIES = {
    # Dense LLM × Quantization Target
    "quant_weight_only_int4": {
        "query": 'ti:GPTQ OR ti:AWQ OR abs:"weight-only quantization"',
        "max": 10, "sort": "relevance",
        "label": "Weight-only + INT4"
    },
    "quant_w8a8": {
        "query": '(ti:SmoothQuant OR ti:"LLM.int8()" OR abs:"weight activation quantization")',
        "max": 10, "sort": "relevance",
        "label": "Weight+Activation (W8A8)"
    },
    "quant_fp8": {
        "query": '(ti:FP8 AND ti:quantization AND ti:LLM) OR ti:"FP8-LLM"',
        "max": 10, "sort": "relevance",
        "label": "FP8 quantization"
    },
    "quant_w4a4": {
        "query": '(ti:W4A4 OR ti:W4A8 OR ti:QuaRot OR abs:"weight 4-bit activation")',
        "max": 10, "sort": "relevance",
        "label": "W4A4/W4A8"
    },
    "quant_kv_cache": {
        "query": '(ti:"KV cache" AND ti:quantization) OR ti:KIVI OR ti:KVQuant OR ti:ZipCache',
        "max": 10, "sort": "relevance",
        "label": "KV Cache quantization"
    },
    
    # MoE × Quantization
    "quant_moe": {
        "query": '(abs:"mixture of experts" AND ti:quantization) OR (abs:Mixtral AND ti:quantization) OR (abs:DeepSeek AND ti:quantization)',
        "max": 10, "sort": "relevance",
        "label": "MoE quantization"
    },
    
    # VLM × Quantization
    "quant_vlm": {
        "query": 'abs:"vision language model" AND ti:quantization OR abs:LLaVA AND ti:quantization OR abs:Qwen-VL AND ti:quantization',
        "max": 10, "sort": "relevance",
        "label": "VLM quantization"
    },
    
    # Granularity × Format
    "quant_vector_codebook": {
        "query": '(ti:AQLM OR ti:QuIP OR ti:GPTVQ OR abs:"vector quantization")',
        "max": 10, "sort": "relevance",
        "label": "Vector/Codebook quantization"
    },
    "quant_mixed_precision": {
        "query": 'abs:"mixed-precision quantization" AND cat:cs.*',
        "max": 10, "sort": "relevance",
        "label": "Mixed-precision quantization"
    },
    "quant_mx_format": {
        "query": '(ti:Microscaling OR ti:MXFP OR abs:"microscaling format" AND ti:quantization)',
        "max": 10, "sort": "relevance",
        "label": "MX Format (Microscaling)"
    },
    "quant_extreme_lowbit": {
        "query": '(ti:BitNet OR abs:"binary quantization" OR abs:"ternary quantization" OR abs:"1-bit LLM")',
        "max": 10, "sort": "relevance",
        "label": "Binary/Ternary quantization"
    },
    
    # Speculative Decoding
    "spec_foundational": {
        "query": 'ti:"speculative decoding" OR ti:"speculative sampling"',
        "max": 10, "sort": "relevance",
        "label": "SpecDec: Foundational"
    },
    "spec_tree_multi": {
        "query": 'ti:SpecInfer OR ti:Sequoia OR (ti:"tree attention" AND ti:speculative)',
        "max": 10, "sort": "relevance",
        "label": "SpecDec: Tree-based"
    },
    "spec_self": {
        "query": 'ti:Eagle OR ti:Medusa OR ti:DFlash OR ti:DSpark OR abs:"self-speculative decoding"',
        "max": 10, "sort": "relevance",
        "label": "SpecDec: Self-speculative (Eagle/Medusa/DFlash/DSpark)"
    },
    "spec_staged": {
        "query": 'ti:Ouroboros OR ti:REST OR abs:"staged speculative decoding"',
        "max": 10, "sort": "relevance",
        "label": "SpecDec: Staged/Cascading"
    },
}


def search_arxiv(query, max_results=10, sort="relevance"):
    params = {
        'search_query': query,
        'max_results': str(max_results),
        'sortBy': 'relevance' if sort == 'relevance' else 'submittedDate',
        'sortOrder': 'descending',
    }
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={'User-Agent': 'HermesSurvey/1.0'})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return ET.parse(resp).getroot()


def parse_results(root):
    ns = NS
    papers = []
    for entry in root.findall('a:entry', ns):
        title = entry.find('a:title', ns).text.strip().replace('\n', ' ')
        raw_id = entry.find('a:id', ns).text.strip()
        arxiv_id = raw_id.split('/abs/')[-1].split('v')[0]
        published = entry.find('a:published', ns).text[:10]
        authors = [a.find('a:name', ns).text for a in entry.findall('a:author', ns)]
        summary = entry.find('a:summary', ns).text.strip().replace('\n', ' ')
        cats = [c.get('term') for c in entry.findall('a:category', ns)]
        papers.append({
            'arxiv_id': arxiv_id,
            'title': title,
            'published': published,
            'authors': authors,
            'categories': cats,
            'abstract': summary,
            'url_abs': f'https://arxiv.org/abs/{arxiv_id}',
            'url_pdf': f'https://arxiv.org/pdf/{arxiv_id}',
        })
    return papers


def main():
    all_results = {}
    
    for key, cfg in QUERIES.items():
        print(f"\nSearching: {cfg['label']} ({key})...")
        sys.stdout.flush()
        try:
            root = search_arxiv(cfg['query'], max_results=cfg['max'], sort=cfg['sort'])
            papers = parse_results(root)
            total = root.find('{http://a9.com/-/spec/opensearch/1.1/}totalResults')
            n_total = total.text if total is not None else '?'
            print(f"  Found: {n_total} total, got {len(papers)}")
            
            all_results[key] = {
                'label': cfg['label'],
                'query': cfg['query'],
                'total': n_total,
                'papers': papers,
            }
            
            # Print titles
            for i, p in enumerate(papers[:5]):
                print(f"    {i+1}. [{p['arxiv_id']}] {p['title'][:80]}")
            
            time.sleep(3.5)  # arxiv rate limit: ~1 req / 3 sec
            
        except Exception as e:
            print(f"  ERROR: {e}")
            all_results[key] = {'label': cfg['label'], 'error': str(e)}
    
    # Save results
    out_path = os.path.join(RESULTS_DIR, 'batch_search_results.json')
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")
    print(f"Total queries: {len(QUERIES)}, successful: {sum(1 for v in all_results.values() if 'papers' in v)}")


if __name__ == '__main__':
    main()
