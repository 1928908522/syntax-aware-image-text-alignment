import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.evaluation.feature_extraction import load_evaluation_samples
from saita.evaluation.perturbation_data import (
    assemble_perturbed_annotations,
    generate_perturbations,
)


class FakeGenerator:
    def __init__(self):
        self.calls = 0

    def generate(self, system_prompt, user_prompt):
        self.calls += 1
        return f"generated {self.calls}"


class PerturbationTest(unittest.TestCase):
    def setUp(self):
        self.annotations = {
            "one.jpg": {"caption": ["caption one", "caption two"]},
            "two.jpg": {"caption": ["caption three"]},
        }

    def test_jsonl_generation_resumes_and_assembles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            generated = root / "generated.jsonl"
            output = root / "assembled.json"
            source.write_text(json.dumps(self.annotations), encoding="utf-8")
            samples = load_evaluation_samples(source)
            generator = FakeGenerator()
            generate_perturbations(samples, generated, "build1", generator)
            generate_perturbations(samples, generated, "build1", generator)
            result = assemble_perturbed_annotations(source, generated, output)

        self.assertEqual(generator.calls, 3)
        self.assertEqual(result["one.jpg"]["caption_false"], ["generated 1", "generated 2"])
        self.assertEqual(result["two.jpg"]["caption_false"], ["generated 3"])

    def test_legacy_text_format_is_supported(self):
        legacy = "caption one\nnegative one\n-\ncaption two\nnegative two\n-\n0\ncaption three\nnegative three\n-\n1\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            generated = root / "legacy.txt"
            output = root / "assembled.json"
            source.write_text(json.dumps(self.annotations), encoding="utf-8")
            generated.write_text(legacy, encoding="utf-8")
            result = assemble_perturbed_annotations(source, generated, output)

        self.assertEqual(result["one.jpg"]["caption_false"], ["negative one", "negative two"])
        self.assertEqual(result["two.jpg"]["caption_false"], ["negative three"])


if __name__ == "__main__":
    unittest.main()
