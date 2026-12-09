from unittest.mock import patch

import numpy as np

from train import assign_pseudo_classes_from_vista, compute_guided_prior_prob, parse_train_args


def settings():
    with patch("sys.argv", ["train.py", "--stage", "corefined", "--split-ratio", "20"]):
        return parse_train_args()


def test_logit_fusion_ramp_and_guidance():
    args = settings()
    prior = np.full((1, 1, 2), 0.25)
    support = np.array([[[True, False]]])
    probs = np.stack([np.full_like(prior, p) for p in (0.25, 0.5, 0.25)])
    args.vista_seed_boost = 0
    for epoch, expected in [(1, 0.25), (16, 0.5), (31, 0.75)]:
        fused, _, _, _, guide = compute_guided_prior_prob(prior, probs, args, epoch, support)
        np.testing.assert_allclose(fused, expected, atol=1e-6)
        np.testing.assert_array_equal(guide, support if epoch == 1 else np.ones_like(support))


def test_side_scores_use_volume_coordinates_and_orientation():
    args = settings()
    mask = np.ones((1, 1, 3), dtype=bool)
    x = np.array([[[0.48, 0.51, 0.52]]])
    probs = np.stack([np.zeros_like(x), np.ones_like(x), np.zeros_like(x)])
    args.class1_is_high_x = True
    assign = assign_pseudo_classes_from_vista
    np.testing.assert_array_equal(assign(mask, probs, x, args, 1), [[[2, 1, 1]]])
    args.class1_is_high_x = False
    np.testing.assert_array_equal(assign(mask, probs, x, args, 1), [[[1, 2, 2]]])
    np.testing.assert_array_equal(assign(mask, probs, x, args, 31), [[[1, 1, 1]]])
