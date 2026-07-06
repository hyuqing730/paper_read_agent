from __future__ import annotations

import argparse
import time

from database import load_papers_for_embedding, update_vector_index_status
from vector_store import build_index, index_status, search


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PaperScout vector index.")
    parser.add_argument("--years", default="2024,2025,2026")
    parser.add_argument("--conferences", default="AAAI,ICLR,ICML,KDD,NeurIPS,SIGIR,WWW")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=0)
    parser.add_argument("--query", default="")
    args = parser.parse_args()

    years = [int(x) for x in parse_csv(args.years)]
    conferences = parse_csv(args.conferences)
    papers = load_papers_for_embedding(conferences, years, with_abstract_only=True)
    if args.limit:
        papers = papers[: args.limit]
    print(f"loaded={len(papers)} years={years} conferences={conferences}")
    started = time.monotonic()
    total_result = {"indexed": 0, "skipped": 0, "errors": 0, "stopped_by_time": 0}
    for start in range(0, len(papers), max(1, args.batch_size)):
        if args.max_seconds and time.monotonic() - started >= args.max_seconds:
            total_result["stopped_by_time"] = 1
            break
        batch = papers[start:start + max(1, args.batch_size)]
        result = build_index(batch)
        for key in ("indexed", "skipped", "errors"):
            total_result[key] += int(result.get(key, 0))
        print(f"batch={start // max(1, args.batch_size) + 1} size={len(batch)} result={result} total={total_result}", flush=True)
    print(f"build_result={total_result}")
    if total_result.get("indexed", 0) > 0 or total_result.get("skipped", 0) > 0:
        for conference in conferences:
            for year in years:
                subset_count = sum(1 for p in papers if p["conference"] == conference and p["year"] == year)
                if subset_count:
                    update_vector_index_status(conference, year, subset_count, "title_abstract", "built")
    print(f"index_status={index_status()}")
    if args.query:
        print(f"search_results={search(args.query, top_k=5, conference_filter=conferences, year_filter=years)}")


if __name__ == "__main__":
    main()
