"""Tests for the shared path registry."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import PathConfigError, resolve_namespace_paths


class PathConfigTest(unittest.TestCase):
    def _write_config(self, directory: Path) -> Path:
        path = directory / "paths.json"
        path.write_text(
            json.dumps(
                {
                    "datasets": {"images": "data/images"},
                    "artifacts": {"features": "outputs/features"},
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_resolves_path_string_list_and_labeled_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = self._write_config(root)
            namespace = argparse.Namespace(
                path_config=config,
                image_root=Path("@datasets.images"),
                semantic_model="@datasets.images/model",
                features=[Path("@artifacts.features/a.pt")],
                labeled="build1=@artifacts.features/build1.pt",
            )

            result = resolve_namespace_paths(namespace)

            self.assertEqual(result.image_root, root / "data/images")
            self.assertEqual(
                result.semantic_model, str(root / "data/images/model")
            )
            self.assertEqual(
                result.features, [root / "outputs/features/a.pt"]
            )
            self.assertEqual(
                result.labeled,
                f"build1={root / 'outputs/features/build1.pt'}",
            )

    def test_expands_environment_variables(self) -> None:
        previous = os.environ.get("SAITA_TEST_ROOT")
        os.environ["SAITA_TEST_ROOT"] = "configured-root"
        try:
            namespace = argparse.Namespace(
                path_config=None,
                output=Path("$SAITA_TEST_ROOT/results.json"),
            )
            result = resolve_namespace_paths(namespace)
            self.assertEqual(result.output, Path("configured-root/results.json"))
        finally:
            if previous is None:
                os.environ.pop("SAITA_TEST_ROOT", None)
            else:
                os.environ["SAITA_TEST_ROOT"] = previous

    def test_alias_requires_configuration(self) -> None:
        namespace = argparse.Namespace(
            path_config=None, output=Path("@artifacts.results")
        )
        with self.assertRaises(PathConfigError):
            resolve_namespace_paths(namespace)


if __name__ == "__main__":
    unittest.main()
