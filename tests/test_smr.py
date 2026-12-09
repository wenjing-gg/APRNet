import torch
from loss import SideAwareDiceCELoss


def test_ccs_uses_all_voxels():
    loss = SideAwareDiceCELoss()
    left = torch.tensor([[1., 0., 0., 0.]])
    right = torch.tensor([[0., 1., 1., 0.]])
    assert loss._cross_swap_loss(right, left, left, right) == 0.75


def test_cao_partial_and_swapped():
    loss = SideAwareDiceCELoss()
    a, b = torch.tensor([[1., 0.]]), torch.tensor([[0., 1.]])
    empty = torch.zeros_like(a)
    assert torch.isclose(loss._centroid_loss(b, a, a, empty), torch.tensor(1.))
    assert torch.isclose(loss._centroid_loss(b, a, a, b), torch.tensor(2.))
    assert loss._centroid_loss(a, a, empty, empty) == 0
    assert torch.isclose(loss._centroid_loss(a, a, a, b), torch.tensor(1.05))
