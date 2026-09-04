#!/usr/bin/env python
"""Reproduce the retained experiment figures. / 复现保留的实验结果图。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.evaluation.feature_analysis import (
    DEFAULT_NEGATIVE_KEYS,
    DEFAULT_PERTURBATION_NAMES,
    collect_perturbation_triplets,
    load_feature_shard,
)
from saita.evaluation.plots import (
    plot_anchor_relative_pca,
    plot_distribution_overlap,
    plot_margin_distribution,
    plot_similarity_kde,
    plot_structure_pca,
    plot_triplet_distances,
)
from saita.evaluation.syntax_plots import plot_syntax_interference
from saita.evaluation.syntax_analysis import (
    SyntaxSimilarityScorer,
    compute_syntax_interference,
    save_syntax_statistics,
)


def _add_style_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--font-family")
    parser.add_argument("--dpi", type=int, default=300)


def _add_comparison_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--baseline-features", type=Path, required=True)
    parser.add_argument("--method-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--negative-key", action="append")
    parser.add_argument("--metrics-output", type=Path)
    _add_style_arguments(parser)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    kde = subparsers.add_parser("similarity-kde", help="Reproduce hist.png")
    _add_comparison_arguments(kde)
    kde.add_argument("--max-negative-samples", type=int, default=30_000)
    kde.add_argument("--seed", type=int, default=42)
    kde.add_argument("--dataset-name", default="Flickr30k")

    margin = subparsers.add_parser("margin", help="Plot margin histogram and CDF")
    _add_comparison_arguments(margin)
    margin.add_argument("--bins", type=int, default=30)

    anchor = subparsers.add_parser("anchor-pca", help="Reproduce triangle.png")
    _add_comparison_arguments(anchor)
    anchor.add_argument("--sample-count", type=int, default=1500)
    anchor.add_argument("--seed", type=int, default=42)

    structure = subparsers.add_parser("structure-pca", help="Reproduce structure.png")
    _add_comparison_arguments(structure)
    structure.add_argument("--sample-count", type=int, default=1500)
    structure.add_argument("--seed", type=int, default=42)

    triplet = subparsers.add_parser("triplet", help="Reproduce triple.png")
    _add_comparison_arguments(triplet)
    triplet.add_argument("--sample-count", type=int, default=5000)
    triplet.add_argument("--seed", type=int, default=42)
    triplet.add_argument("--dataset-name", default="Flickr30k")

    dor = subparsers.add_parser("dor", help="Reproduce dor2.png")
    _add_comparison_arguments(dor)
    dor.add_argument("--bins", type=int, default=40)
    dor.add_argument("--perturbation-name", action="append")

    syntax = subparsers.add_parser("syntax-correlation", help="Reproduce table1.png")
    syntax.add_argument("--annotations", type=Path, required=True)
    syntax.add_argument("--features", type=Path, required=True)
    syntax.add_argument("--output", type=Path, required=True)
    syntax.add_argument("--statistics-output", type=Path)
    syntax.add_argument("--negative-feature-key", default="text_feature_false")
    syntax.add_argument("--spacy-model", default="en_core_web_lg")
    syntax.add_argument("--semantic-model", required=True)
    syntax.add_argument("--bin-width", type=float, default=0.1)
    _add_style_arguments(syntax)
    return parse_args_with_paths(parser)


def _save_metrics(metrics, output_path: Path | None) -> None:
    if output_path is None or metrics is None:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def _load_triplets(args: argparse.Namespace):
    baseline_records = load_feature_shard(args.baseline_features)
    method_records = load_feature_shard(args.method_features)
    negative_keys = tuple(args.negative_key or DEFAULT_NEGATIVE_KEYS)
    return (
        baseline_records,
        method_records,
        collect_perturbation_triplets(baseline_records, negative_keys),
        collect_perturbation_triplets(method_records, negative_keys),
        negative_keys,
    )


def main() -> None:
    args = parse_args()
    if args.command == "syntax-correlation":
        scorer = SyntaxSimilarityScorer(args.spacy_model, args.semantic_model)
        result = compute_syntax_interference(
            args.annotations,
            args.features,
            scorer,
            args.negative_feature_key,
            args.bin_width,
        )
        plot_syntax_interference(
            result, args.output, args.language, args.font_family, args.dpi
        )
        if args.statistics_output:
            save_syntax_statistics(result, args.statistics_output)
        return

    if args.command == "similarity-kde":
        baseline_records = load_feature_shard(args.baseline_features)
        method_records = load_feature_shard(args.method_features)
        negative_keys = tuple(args.negative_key or DEFAULT_NEGATIVE_KEYS)
        metrics = plot_similarity_kde(
            baseline_records,
            method_records,
            args.output,
            args.max_negative_samples,
            args.seed,
            negative_keys,
            args.dataset_name,
            args.language,
            args.font_family,
            args.dpi,
        )
        _save_metrics(metrics, args.metrics_output)
        return
    if args.command == "triplet":
        baseline_records = load_feature_shard(args.baseline_features)
        method_records = load_feature_shard(args.method_features)
        metrics = plot_triplet_distances(
            baseline_records,
            method_records,
            args.output,
            args.sample_count,
            args.seed,
            args.dataset_name,
            args.language,
            args.font_family,
            args.dpi,
        )
        _save_metrics(metrics, args.metrics_output)
        return

    baseline_records, method_records, baseline, method, negative_keys = _load_triplets(args)
    metrics = None
    if args.command == "margin":
        metrics = plot_margin_distribution(
            baseline, method, args.output, args.bins, args.language, args.font_family, args.dpi
        )
    elif args.command == "anchor-pca":
        plot_anchor_relative_pca(
            baseline, method, args.output, args.sample_count, args.seed,
            args.language, args.font_family, args.dpi
        )
    elif args.command == "structure-pca":
        metrics = plot_structure_pca(
            baseline, method, args.output, args.sample_count, args.seed,
            args.language, args.font_family, args.dpi
        )
    elif args.command == "dor":
        names = tuple(args.perturbation_name or DEFAULT_PERTURBATION_NAMES)
        if len(names) != len(negative_keys):
            raise ValueError("Perturbation names and negative keys must have equal lengths")
        metrics = plot_distribution_overlap(
            baseline, method, args.output, args.bins, names,
            args.language, args.font_family, args.dpi
        )
    _save_metrics(metrics, args.metrics_output)


if __name__ == "__main__":
    main()
