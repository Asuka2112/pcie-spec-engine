"""Best-first draft-tree construction and target-distribution verification."""

from dataclasses import dataclass
import heapq
import itertools

import torch


@dataclass(frozen=True)
class Node:
    token: int
    parent: int
    depth: int
    score: float


@torch.inference_mode()
def grow_tree(head, features, root_token, *, depth, top_k, budget):
    if min(depth, top_k, budget) < 1:
        raise ValueError("Tree limits must be positive.")
    device = head.token_ids.device
    nodes = [Node(root_token, -1, 0, 0.0)]
    root_state = head.initial_state(features.reshape(1, -1))
    state, logits = head.step(root_state, torch.tensor([root_token], device=device))
    states = [state]
    heap = []
    tie = itertools.count()

    def enqueue(parent, scores):
        scores, indices = torch.log_softmax(scores.float().flatten(), dim=0).topk(
            min(top_k, head.token_ids.numel()),
        )
        for score, token in zip(scores.tolist(), head.token_ids[indices].tolist(), strict=True):
            path_score = nodes[parent].score + score
            heapq.heappush(heap, (-path_score, next(tie), parent, token))

    enqueue(0, logits)
    while heap and len(nodes) - 1 < budget:
        negative_score, _, parent, token = heapq.heappop(heap)
        level = nodes[parent].depth + 1
        node = Node(token, parent, level, -negative_score)
        nodes.append(node)
        state, scores = head.step(states[parent], torch.tensor([token], device=device))
        states.append(state)
        if level < depth:
            enqueue(len(nodes) - 1, scores)
    return nodes


@torch.inference_mode()
def grow_trees(head, contexts, *, top_k, budget):
    """Advance one best-first frontier entry per request in a single model step."""
    if not contexts:
        return []
    if min(top_k, budget) < 1 or any(depth < 1 for _, _, depth in contexts):
        raise ValueError("Tree limits must be positive.")
    device = head.token_ids.device
    roots = [token for _, token, _ in contexts]
    trees = [[Node(token, -1, 0, 0.0)] for token in roots]
    heaps = [[] for _ in contexts]
    states = [[] for _ in contexts]
    tie = itertools.count()
    active = list(range(len(contexts)))
    tokens = roots
    hidden = head.initial_state(torch.stack([features for features, _, _ in contexts]))

    while active:
        next_state, logits = head.step(hidden, torch.tensor(tokens, device=device))
        width = min(top_k, head.token_ids.numel())
        values, indices = torch.log_softmax(logits.float(), dim=-1).topk(width, dim=-1)
        scores = values.tolist()
        guesses = head.token_ids[indices].tolist()
        next_active, next_tokens, next_hidden = [], [], []
        for row, request in enumerate(active):
            nodes = trees[request]
            index = len(states[request])
            states[request].append(next_state[row])
            if nodes[index].depth < contexts[request][2]:
                for score, token in zip(scores[row], guesses[row], strict=True):
                    priority = -(nodes[index].score + score)
                    heapq.heappush(heaps[request], (priority, next(tie), index, token))
            if heaps[request] and len(nodes) - 1 < budget:
                score, _, source, token = heapq.heappop(heaps[request])
                nodes.append(Node(token, source, nodes[source].depth + 1, -score))
                next_active.append(request)
                next_tokens.append(token)
                next_hidden.append(states[request][source])
        active, tokens = next_active, next_tokens
        if active:
            hidden = torch.stack(next_hidden)
    return trees


def verification_layout(prefix_length, nodes, *, dtype):
    if prefix_length < 1 or not nodes:
        raise ValueError("Verification requires a committed prefix and a root.")
    count = prefix_length + len(nodes)
    allowed = torch.zeros((count, count), dtype=torch.bool)
    allowed[:prefix_length, :prefix_length] = torch.ones((prefix_length, prefix_length),
                                                       dtype=torch.bool).tril()
    allowed[prefix_length:, :prefix_length] = True
    for index in range(len(nodes)):
        ancestor = index
        while ancestor >= 0:
            allowed[prefix_length + index, prefix_length + ancestor] = True
            ancestor = nodes[ancestor].parent
    mask = torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, torch.finfo(dtype).min)
    positions = torch.tensor([*range(prefix_length), *(prefix_length + n.depth for n in nodes)],
                             dtype=torch.long)
    return mask[None, None], positions[None]


def draw(logits, temperature, generator):
    if temperature == 0:
        return int(logits.argmax().item())
    probabilities = torch.softmax(logits.detach().float().cpu() / temperature, dim=-1)
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def accept_path(nodes, target_logits, *, temperature, generator, remaining, greedy_check=None):
    """Include the known root and sample subsequent tokens from target rows only."""
    if remaining < 1:
        raise ValueError("At least one output token must remain.")
    children = {(node.parent, node.token): i for i, node in enumerate(nodes) if i != 0}
    visited = [0]
    while len(visited) < remaining:
        parent = visited[-1]
        logits = target_logits[parent]
        if temperature == 0 and greedy_check is not None:
            next_token = greedy_check(logits, visited)
        else:
            next_token = draw(logits, temperature, generator)
        child = children.get((parent, next_token))
        if child is None:
            return visited, next_token
        visited.append(child)
    return visited, None
