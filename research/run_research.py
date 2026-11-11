from __future__ import annotations

import argparse

from marketnlp.config import load_config
from marketnlp.research import save_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the complete research output pack.")
    parser.add_argument("--config", default="configs/demo.yml")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    print(save_results(load_config(args.config), args.output).to_string(index=False))


if __name__ == "__main__":
    main()
