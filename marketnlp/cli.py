from __future__ import annotations

import argparse

from marketnlp.config import load_config
from marketnlp.research import save_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SEC filing NLP research pipeline.")
    parser.add_argument("--config", default="configs/demo.yml")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    summary = save_results(load_config(args.config), args.output)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
