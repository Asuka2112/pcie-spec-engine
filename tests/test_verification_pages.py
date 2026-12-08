import torch

from minisgl.scheduler.spec_decode import ancestor_mask, page_partition
from spec_engine.tree import Node


def test_rejected_pages_are_disjoint_and_accepted_pages_follow_logical_order():
    slots = torch.tensor([17, 26, 12, 45], dtype=torch.int32)
    kept, rejected = page_partition(slots, [0, 2, 3])
    assert kept.tolist() == [17, 12, 45]
    assert rejected.tolist() == [26]


def test_verification_mask_excludes_siblings():
    tree = [Node(1, -1, 0, 0), Node(2, 0, 1, -1), Node(3, 0, 1, -2), Node(4, 1, 2, -3)]
    mask = ancestor_mask(3, tree).view(4, 7)
    assert mask[3].tolist() == [True, True, True, True, True, False, True]
