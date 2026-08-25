import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.training.initial_alignment import train_global_alignment


class GlobalAlignmentTrainingSmokeTest(unittest.TestCase):
    def test_global_training_writes_component_checkpoints(self):
        samples = [
            {
                "image_feature": torch.randn(1, 4),
                "caption_embed": torch.randn(1, 4),
            }
            for _ in range(2)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_path = root / "features.pt"
            output_dir = root / "checkpoints"
            torch.save(samples, data_path)

            train_global_alignment(
                data_paths=[data_path],
                output_dir=output_dir,
                device=torch.device("cpu"),
                epochs=1,
                batch_size=2,
                input_dim=4,
                hidden_dim=8,
                output_dim=4,
                residual_layers=1,
                dropout=0.0,
                num_workers=0,
            )

            self.assertTrue((output_dir / "image_encoder.pt").is_file())
            self.assertTrue((output_dir / "text_encoder.pt").is_file())
            self.assertTrue((output_dir / "training_state.pt").is_file())


if __name__ == "__main__":
    unittest.main()
