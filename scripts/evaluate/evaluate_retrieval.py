#!/usr/bin/env python
"""Evaluate standard and perturbed image-to-text retrieval. / 评估正常及扰动图文检索。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.evaluation.feature_analysis import DEFAULT_NEGATIVE_KEYS, load_feature_shard
from saita.evaluation.retrieval_metrics import evaluate_retrieval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        choices=("standard", "perturbed", "both"),
        default="both",
    )
    parser.add_argument("--k", type=int, action="append", dest="ks")
    parser.add_argument("--negative-key", action="append")
    parser.add_argument("--output", type=Path)
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    records = load_feature_shard(args.features)
    protocols = (
        ("standard", "perturbed") if args.protocol == "both" else (args.protocol,)
    )
    ks = tuple(args.ks or (1, 5, 10))
    negative_keys = tuple(args.negative_key or DEFAULT_NEGATIVE_KEYS)
    reports = {
        protocol: evaluate_retrieval(records, protocol, ks, negative_keys).to_dict()
        for protocol in protocols
    }
    result = reports if args.protocol == "both" else reports[args.protocol]
    serialized = json.dumps(result, indent=2)
    print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
