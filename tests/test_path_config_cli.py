"""CLI integration test for path aliases and subcommands."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths


class PathConfigCliTest(unittest.TestCase):
    def test_resolves_alias_after_subcommand_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = root / "paths.json"
            config.write_text(
                json.dumps({"artifacts": {"results": "results"}}),
                encoding="utf-8",
            )
            parser = argparse.ArgumentParser()
            add_path_config_argument(parser)
            subparsers = parser.add_subparsers(dest="command", required=True)
            evaluate = subparsers.add_parser("evaluate")
            evaluate.add_argument("--output", type=Path, required=True)

            arguments = [
                "tool",
                "--path-config",
                str(config),
                "evaluate",
                "--output",
                "@artifacts.results/metrics.json",
            ]
            with patch.object(sys, "argv", arguments):
                namespace = parse_args_with_paths(parser)

            self.assertEqual(namespace.command, "evaluate")
            self.assertEqual(namespace.output, root / "results/metrics.json")


if __name__ == "__main__":
    unittest.main()
