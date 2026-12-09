from argparse import Namespace
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import torch

from dataset import load_split_cases, load_training_pair
from train import apply_stage_defaults, get_current_lr, parse_train_args, save_if_best


class TrainingTest(unittest.TestCase):
    def test_presets_and_schedule(self):
        for dataset, epochs, batch in [
            ("NasalSeg", (50, 50, 150), 4),
            ("ToothFairy3", (150, 150, 150), 16),
        ]:
            for stage, count in zip(("unsup", "sup", "corefined"), epochs):
                with patch("sys.argv", ["train.py", "--stage", stage, "--dataset", dataset, "--split-ratio", "20"]):
                    args = parse_train_args()
                apply_stage_defaults(args)
                self.assertEqual((args.max_epochs, args.batchsize), (count, batch))
                self.assertEqual((args.swap_loss_weight, args.centroid_loss_weight), (0.5, 0.2))
                self.assertAlmostEqual(get_current_lr(1, args), 2e-5)
                self.assertAlmostEqual(get_current_lr(5, args), 1e-4)
                self.assertAlmostEqual(get_current_lr(count, args), 1e-6)

    def test_training_checkpoint(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "best_model.pth")
            best = float("inf")
            for epoch, loss in enumerate((0.6, 0.3, 0.5), 1):
                best = save_if_best(path, model, optimizer, epoch, Namespace(), loss, best)
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual((ckpt["epoch"], ckpt["selection_split"]), (2, "train"))

    def test_training_split_and_array_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arr = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
            for folder in ("images", "labels"):
                (root / folder).mkdir()
                sitk.WriteImage(sitk.GetImageFromArray(arr), str(root / folder / "a.nii.gz"))
            path = root / "splits.json"
            split = {"train": {"20": {"labeled": ["a"]}}, "test": ["absent"]}
            path.write_text(json.dumps(split))
            cases, _ = load_split_cases(tmp, str(path), "20")
            pair = load_training_pair(vars(cases[0]), 0, 100)
            np.testing.assert_array_equal(pair["label"], arr)
            np.testing.assert_allclose(pair["image"], arr / 23)
            split["test"] = ["a.nii.gz"]
            path.write_text(json.dumps(split))
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                load_split_cases(tmp, str(path), "20")
