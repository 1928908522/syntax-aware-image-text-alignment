import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.data.syntax_graph import build_syntax_graph


class FakeEncoder:
    def encode_text(self, text):
        return torch.tensor([[float(len(text))]])


class SyntaxGraphTest(unittest.TestCase):
    def test_repeated_words_keep_distinct_nodes(self):
        root = SimpleNamespace(i=1)
        tokens = [
            SimpleNamespace(i=0, text="dogs", dep_="nsubj", head=root),
            SimpleNamespace(i=1, text="chase", dep_="ROOT", head=root),
            SimpleNamespace(i=2, text="dogs", dep_="dobj", head=root),
        ]

        graph = build_syntax_graph(
            "dogs chase dogs", lambda _text: tokens, FakeEncoder()
        )

        self.assertEqual(graph.secondary_node[1]["pre_node"], [0, 1, 2])
        self.assertEqual(graph.terminal_node, {1})
        self.assertTrue({0, 1, 2}.issubset(graph.embs_set))


if __name__ == "__main__":
    unittest.main()
