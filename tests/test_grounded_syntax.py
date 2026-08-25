import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.data.grounded_syntax import build_visual_syntax_graph


class FakeEncoder:
    def encode_text(self, _text):
        return torch.zeros(1, 4)

    def encode_image(self, _image):
        return torch.ones(1, 4)


class GroundedSyntaxTest(unittest.TestCase):
    @patch("saita.data.grounded_syntax.apply_grounding_mask")
    @patch("saita.data.grounded_syntax.predict_mask", return_value=torch.ones(8, 8))
    def test_noun_node_receives_local_visual_feature(self, _predict, apply_mask):
        image = Image.new("RGB", (8, 8), "white")
        apply_mask.return_value = image
        root = SimpleNamespace(i=1, text="runs", dep_="ROOT", tag_="VB")
        root.head = root
        noun = SimpleNamespace(
            i=0, text="dog", dep_="nsubj", tag_="NN", head=root
        )
        tokens = [noun, root]

        graph, localized_nodes = build_visual_syntax_graph(
            caption="dog runs",
            image=image,
            nlp=lambda _caption: tokens,
            feature_encoder=FakeEncoder(),
            grounding_model=SimpleNamespace(),
            image_mapping=torch.nn.Identity(),
            device=torch.device("cpu"),
            image_size=8,
        )

        self.assertEqual(localized_nodes, 1)
        self.assertTrue(
            torch.equal(graph.embs_set[0], torch.full((1, 4), 0.5))
        )


if __name__ == "__main__":
    unittest.main()
