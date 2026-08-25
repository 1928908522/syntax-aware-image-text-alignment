import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.data.alignment_features import load_annotations, object_directory_name


class AlignmentFeatureTest(unittest.TestCase):
    def test_load_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captions.json"
            path.write_text(
                json.dumps({"1": {"caption": ["a caption"]}}),
                encoding="utf-8",
            )
            records = load_annotations(path)

        self.assertEqual(records[0].image_id, "1")
        self.assertEqual(records[0].captions, ("a caption",))

    def test_coco_object_directory_name(self):
        result = object_directory_name(
            "COCO_train2014_000000123456.jpg", "coco"
        )
        self.assertEqual(result, "000000123456")


if __name__ == "__main__":
    unittest.main()
