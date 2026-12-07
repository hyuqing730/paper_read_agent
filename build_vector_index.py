"""Compatibility entry point for local vector indexing."""
import argparse
from paper_scout.database import init_db, load_papers
from paper_scout.workflow import prepare_index

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", default="2024,2025,2026")
    parser.add_argument("--conferences", default="AAAI,ICLR,ICML,KDD,NeurIPS,SIGIR,WWW")
    args = parser.parse_args()
    init_db()
    papers = load_papers(args.conferences.split(","), [int(x) for x in args.years.split(",")])
    print(prepare_index(papers))
