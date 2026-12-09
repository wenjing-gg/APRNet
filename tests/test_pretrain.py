import unittest

import numpy as np
import SimpleITK as sitk
import torch

from PriorNet import PriorNet, PriorNetConfig
from train import stage_one_logits, stage_one_prediction


class PretrainingTest(unittest.TestCase):
    def test_merged_probabilities_and_gradients(self):
        logits = torch.tensor([0.5, 0.0, -0.1]).view(1, 3, 1, 1, 1).requires_grad_()
        binary = stage_one_logits(logits)
        expected = logits.softmax(1)[:, 1:].sum(1)
        torch.testing.assert_close(binary.softmax(1)[:, 1], expected)
        torch.testing.assert_close(binary, stage_one_logits(logits[:, [0, 2, 1]]))
        (-binary.log_softmax(1)[:, 1]).sum().backward()
        self.assertTrue((logits.grad[:, 1:] < 0).all())

    def test_spatial_assignment_only_for_e2(self):
        logits = torch.zeros(1, 3, 1, 1, 3)
        logits[:, 0] = torch.tensor([0.5, 2.0, 0.5])
        np.testing.assert_array_equal(stage_one_prediction(logits, True), [[[2, 0, 1]]])
        np.testing.assert_array_equal(stage_one_prediction(logits, False), [[[1, 0, 2]]])

    def test_internal_air_and_border_components(self):
        vol = np.zeros((24, 24, 24), dtype=np.float32)
        vol[8:16, 8:16, 8:16] = -1000
        vol[12, 12, 12] = 0
        vol[:3, 5:7, 5:7] = -1000
        vol[-3:, 15:17, 15:17] = -1000
        image = sitk.GetImageFromArray(vol)
        prior = PriorNet(PriorNetConfig(head_closing_mm=2))
        prob, mask = prior.anatomy_prior(vol, {"sitk_image": image})
        self.assertGreater(prob[9, 9, 9], prob[12, 12, 12])
        expected = np.zeros_like(mask)
        expected[8:16, 8:16, 8:16] = True
        np.testing.assert_array_equal(mask, expected)
