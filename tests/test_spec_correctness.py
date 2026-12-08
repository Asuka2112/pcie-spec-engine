import pytest
import torch

from spec_engine.tree import Node, accept_path, verification_layout


def test_tree_mask_excludes_siblings_and_uses_depth_for_rope():
    nodes = [Node(5, -1, 0, 0), Node(6, 0, 1, -1), Node(7, 0, 1, -2), Node(8, 1, 2, -3)]
    mask, positions = verification_layout(2, nodes, dtype=torch.bfloat16)
    assert positions.tolist() == [[0, 1, 2, 3, 3, 4]]
    assert mask[0, 0, 5].eq(0).tolist() == [True, True, True, True, False, True]
    assert mask[0, 0, 3].eq(0).tolist() == [True, True, True, True, False, False]


def test_greedy_acceptance_matches_verified_target_tokens_with_mismatch():
    nodes = [Node(2, -1, 0, 0), Node(1, 0, 1, -1), Node(0, 0, 1, -2)]
    logits = torch.tensor([[0.0, 2.0, -1.0], [-1.0, 0.0, 3.0], [2.0, 0.0, 0.0]])
    visited, emitted = accept_path(nodes, logits, temperature=0,
                                   generator=torch.Generator(), remaining=4)
    assert [nodes[i].token for i in visited] + [emitted] == [2, 1, 2]


@pytest.mark.parametrize("temperature", [0.6, 1.0])
def test_random_sampling_distribution_is_independent_of_pruned_tree(temperature):
    logits = torch.tensor([[0.0, 0.8, 0.2], [0.1, 0.4, 0.2]])
    rng = torch.Generator().manual_seed(201138)
    nodes = [Node(2, -1, 0, 0), Node(1, 0, 1, -1)]
    histogram = torch.zeros(3)
    draws = 6000
    for _ in range(draws):
        visited, emitted = accept_path(nodes, logits, temperature=temperature,
                                       generator=rng, remaining=2)
        second = nodes[visited[1]].token if len(visited) > 1 else emitted
        histogram[second] += 1
    target = torch.softmax(logits[0] / temperature, dim=-1)
    torch.testing.assert_close(histogram / draws, target, atol=0.025, rtol=0)


def test_greedy_checker_can_recompute_a_packed_near_tie():
    nodes = [Node(2, -1, 0, 0), Node(1, 0, 1, -1)]
    logits = torch.tensor([[0.0, 1.125, 1.0], [0.0, 1.0, 0.0]])
    visited, next_token = accept_path(
        nodes, logits, temperature=0, generator=torch.Generator(), remaining=2,
        greedy_check=lambda _row, _path: 2,
    )
    assert visited == [0]
    assert next_token == 2


def test_batched_tree_matches_independent_best_first_frontiers():
    from spec_engine.tree import grow_tree, grow_trees

    class DeterministicHead:
        token_ids = torch.arange(4)

        @staticmethod
        def initial_state(features):
            return features

        @staticmethod
        def step(hidden, tokens):
            updated = hidden + tokens[:, None] + 1
            indices = torch.arange(4).expand(len(tokens), -1)
            logits = -(indices - updated.to(torch.long) % 4).abs().float()
            return updated, logits

    head = DeterministicHead()
    contexts = [(torch.tensor([0.0]), 1, 1), (torch.tensor([2.0]), 2, 4), (torch.tensor([1.0]), 0, 2)]
    expected = [grow_tree(head, features, token, depth=depth, top_k=2, budget=7)
                for features, token, depth in contexts]
    assert grow_trees(head, contexts, top_k=2, budget=7) == expected
