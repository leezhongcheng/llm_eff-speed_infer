#!/usr/bin/env python3
"""
Batch retry Semantic Scholar citation lookups with rate-limit awareness.
Reads citation_data.json, retries failed entries one at a time with delays.
"""

from __future__ import annotations
import json
import time
import sys
import urllib.request
import urllib.error

CITATION_DATA = "wiki/raw/search_results/citation_data.json"
SLEEP_SECONDS = 5  # seconds between requests to avoid 429
API_URL = "https://api.semanticscholar.org/graph/v1/paper/ArXiv:{}?fields=citationCount,influentialCitationCount,title,year"


def fetch_citation(arxiv_id: str) -> dict | None:
    """Fetch citation data from Semantic Scholar. Returns None on error."""
    url = API_URL.format(arxiv_id)
    try:
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "llm-eff-speed-infer-research/1.0")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            return {
                "citations": data.get("citationCount"),
                "influential": data.get("influentialCitationCount"),
                "title": data.get("title", ""),
                "year": data.get("year"),
            }
    except urllib.error.HTTPError as e:
        print(f"  HTTP {e.code}: {e.reason}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"  Error: {e}", file=sys.stderr)
        return None


def main():
    with open(CITATION_DATA) as f:
        data = json.load(f)

    # Find failed entries
    failed = {
        aid: info
        for aid, info in data.items()
        if "error" in info or "citations" not in info
    }

    if not failed:
        print("All citations already fetched!")
        return

    print(f"Retrying {len(failed)} failed entries with {SLEEP_SECONDS}s delay...")

    success = 0
    for i, (aid, info) in enumerate(failed.items(), 1):
        label = info.get("label", aid)
        print(f"[{i}/{len(failed)}] {aid} ({label}) ... ", end="", flush=True)

        result = fetch_citation(aid)
        if result:
            data[aid] = {
                "label": label,
                "title": result["title"],
                "year": result["year"],
                "citations": result["citations"],
                "influential": result["influential"],
            }
            print(f"citations={result['citations']}")
            success += 1
        else:
            print("FAILED (will retry next run)")

        if i < len(failed):
            time.sleep(SLEEP_SECONDS)

    # Save results
    with open(CITATION_DATA, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\nDone: {success}/{len(failed)} fetched successfully.")
    print(f"Total with citation data: {sum(1 for v in data.values() if 'citations' in v)}/{len(data)}")


if __name__ == "__main__":
    main()
