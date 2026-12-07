"""Compatibility entry point; prefer paper-scout run --enrich-limit."""
from paper_scout.source_native_enrichment import main

if __name__ == "__main__":
    main()
