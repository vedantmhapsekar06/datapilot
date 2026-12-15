"""Download the benchmark datasets listed under `benchmark.datasets` in config.yaml.

Usage (from the repo root):  python -m benchmarks.fetch_data
"""

from __future__ import annotations

import argparse
import io
import logging
import sys

import httpx
import pandas as pd

from datapilot.config import get_settings, setup_logging

logger = logging.getLogger("benchmarks.fetch_data")

EXPECTED_COLUMNS = {
    "titanic": {"survived", "pclass", "sex", "age", "fare", "embark_town"},
    "penguins": {"species", "island", "bill_length_mm", "body_mass_g", "sex"},
    "flights": {"year", "month", "passengers"},
}


def fetch(force: bool = False) -> int:
    """Download each dataset that is missing (or all with force). Returns an exit code."""
    settings = get_settings()
    data_dir = settings.resolve(settings.benchmark.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name, url in settings.benchmark.datasets.items():
        target = data_dir / f"{name}.csv"
        if target.exists() and not force:
            logger.info("%s already present (%s); use --force to re-download", name, target)
            continue
        try:
            response = httpx.get(url, timeout=30, follow_redirects=True)
            response.raise_for_status()
            frame = pd.read_csv(io.StringIO(response.text))
        except (httpx.HTTPError, pd.errors.ParserError) as exc:
            logger.error("Could not fetch %s from %s: %s", name, url, exc)
            failures += 1
            continue
        missing = EXPECTED_COLUMNS.get(name, set()) - set(frame.columns)
        if missing:
            logger.error("%s is missing expected columns %s; not saved", name, sorted(missing))
            failures += 1
            continue
        target.write_text(response.text, encoding="utf-8")
        logger.info("Saved %s: %d rows x %d cols -> %s", name, *frame.shape, target)
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()
    setup_logging()
    sys.exit(fetch(force=args.force))


if __name__ == "__main__":
    main()
