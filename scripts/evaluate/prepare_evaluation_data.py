#!/usr/bin/env python
"""Prepare perturbations and evaluation features. / 准备扰动文本与评估特征。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.evaluation.baseline_encoders import BaselineConfig, create_baseline_encoder
from saita.evaluation.feature_extraction import (
    extract_features,
    load_evaluation_samples,
    merge_feature_sets,
)
from saita.evaluation.aligned_encoder import ProjectedFeatureEncoder
from saita.evaluation.perturbation_data import (
    PERTURBATION_TYPES,
    OllamaGenerator,
    assemble_perturbed_annotations,
    generate_perturbations,
)

BASELINES = ("clip", "smartclip", "longclip", "bge-vl", "metaclip", "openclip", "vista")


def _add_baseline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-model", choices=BASELINES, default="clip")
    parser.add_argument("--model-name")
    parser.add_argument("--pretrained")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--processor-name")
    parser.add_argument("--model-weight", type=Path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="LLM perturbation generation")
    generate.add_argument("--annotations", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--perturbation", choices=PERTURBATION_TYPES, required=True)
    generate.add_argument("--model", default="qwen2.5:7b-instruct-q4_K_M")
    generate.add_argument("--ollama-url", default="http://localhost:11434")
    generate.add_argument("--temperature", type=float, default=0.3)
    generate.add_argument("--timeout", type=float, default=300.0)
    generate.add_argument("--limit", type=int)
    generate.add_argument("--overwrite", action="store_true")

    assemble = subparsers.add_parser("assemble", help="Build evaluation JSON")
    assemble.add_argument("--annotations", type=Path, required=True)
    assemble.add_argument("--generations", type=Path, required=True)
    assemble.add_argument("--output", type=Path, required=True)
    assemble.add_argument("--limit", type=int)

    method = subparsers.add_parser(
        "extract-method", help="Project frozen features with trained mappings"
    )
    method.add_argument("--annotations", type=Path, required=True)
    method.add_argument("--image-root", type=Path, required=True)
    method.add_argument("--output", type=Path, required=True)
    method.add_argument("--image-checkpoint", type=Path, required=True)
    method.add_argument("--text-checkpoint", type=Path, required=True)
    method.add_argument("--input-dim", type=int, default=768)
    method.add_argument("--hidden-dim", type=int, default=1024)
    method.add_argument("--output-dim", type=int, default=768)
    method.add_argument("--residual-layers", type=int, default=10)
    method.add_argument("--dropout", type=float, default=0.2)
    method.add_argument("--limit", type=int)
    method.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    _add_baseline_arguments(method)

    merge = subparsers.add_parser("merge", help="Merge perturbation feature shards")
    merge.add_argument(
        "--feature",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeat for build1, build2, build3, build4, and neutral",
    )
    merge.add_argument("--output", type=Path, required=True)
    return parse_args_with_paths(parser)


def _baseline_config(args: argparse.Namespace, normalize: bool) -> BaselineConfig:
    return BaselineConfig(
        name=args.base_model,
        device=torch.device(args.device),
        model_name=args.model_name,
        pretrained=args.pretrained,
        checkpoint=args.checkpoint,
        source_root=args.source_root,
        processor_name=args.processor_name,
        model_weight=args.model_weight,
        normalize=normalize,
    )


def _parse_feature_paths(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        label, separator, path = value.partition("=")
        if not separator or not label or not path:
            raise ValueError(f"Invalid --feature value: {value!r}")
        if label in result:
            raise ValueError(f"Duplicate feature label: {label}")
        result[label] = Path(path)
    return result


def main() -> None:
    args = parse_args()
    if args.command == "generate":
        samples = load_evaluation_samples(args.annotations, limit=args.limit)
        generator = OllamaGenerator(
            args.model, args.ollama_url, args.temperature, args.timeout
        )
        generate_perturbations(
            samples,
            args.output,
            args.perturbation,
            generator,
            resume=not args.overwrite,
        )
    elif args.command == "assemble":
        assemble_perturbed_annotations(
            args.annotations, args.generations, args.output, args.limit
        )
    elif args.command == "extract-method":
        device = torch.device(args.device)
        base_encoder = create_baseline_encoder(_baseline_config(args, normalize=False))
        encoder = ProjectedFeatureEncoder(
            base_encoder,
            args.image_checkpoint,
            args.text_checkpoint,
            device,
            args.input_dim,
            args.hidden_dim,
            args.output_dim,
            args.residual_layers,
            args.dropout,
        )
        samples = load_evaluation_samples(args.annotations, limit=args.limit)
        extract_features(samples, args.image_root, args.output, encoder)
    elif args.command == "merge":
        merge_feature_sets(_parse_feature_paths(args.feature), args.output)


if __name__ == "__main__":
    main()
