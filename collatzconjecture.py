"""
Inverse Collatz tree starting from 1.

Forward Collatz: even n -> n//2 ; odd n -> 3*n + 1

Going *backward* from a value x, the possible predecessors are:
  - 2*x                    (always; halving is the inverse of doubling)
  - (x - 1) // 3           when (x - 1) % 3 == 0 and the result is odd and > 0
    (inverse of 3*n + 1 for odd n)

We use BFS so nodes are discovered in order of inverse-step distance from 1.
DFS would explore one branch very deep first; both are fine for "listing" nodes,
but BFS gives a predictable breadth-first ordering and matches common visualizations.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class CollatzNode:
    """One number in the inverse tree; children are predecessors (larger values)."""

    value: int
    children: list[CollatzNode] = field(default_factory=list)


def inverse_predecessors(x: int) -> list[int]:
    """All n such that one forward Collatz step from n equals x."""
    out: list[int] = [2 * x]
    if (x - 1) % 3 == 0:
        p = (x - 1) // 3
        if p > 0 and p % 2 == 1:
            out.append(p)
    return out


def build_inverse_collatz_tree_bfs(
    max_nodes: int | None = 5000,
) -> tuple[CollatzNode, list[int], dict[int, CollatzNode]]:
    """
    BFS from 1; each node links only to children that are newly discovered
    (so the structure is a tree, not the full graph with back-edges).

    Returns (root, values_in_bfs_order, value_to_node).
    """
    root = CollatzNode(1)
    nodes: dict[int, CollatzNode] = {1: root}
    order: list[int] = [1]
    q: deque[CollatzNode] = deque([root])

    while q:
        if max_nodes is not None and len(order) >= max_nodes:
            break
        current = q.popleft()
        for pred in inverse_predecessors(current.value):
            if pred in nodes:
                continue
            if max_nodes is not None and len(order) >= max_nodes:
                break
            child = CollatzNode(pred)
            nodes[pred] = child
            current.children.append(child)
            order.append(pred)
            q.append(child)

    return root, order, nodes


def collect_values_dfs(node: CollatzNode) -> list[int]:
    """Pre-order DFS over the tree (for comparison with BFS discovery order)."""
    out = [node.value]
    for c in node.children:
        out.extend(collect_values_dfs(c))
    return out


def compare_visited_to_integers_1_through(
    visited: set[int],
    upper: int,
    *,
    title: str | None = None,
    preview_missing: int = 60,
    max_scan: int = 2_000_000,
) -> None:
    """
    Compare visited nodes to every integer in 1..upper (inclusive).

    Only counts a node as "visited" if its value lies in that interval.

    The inverse-Collatz BFS does not enumerate every integer ≤ upper in one run;
    many integers may be missing until the tree is explored further (and the
    Collatz conjecture claims every positive integer eventually reaches 1 forward).
    """
    if not visited:
        print("No visited nodes to compare.")
        return
    if upper < 1:
        print("upper must be >= 1.")
        return

    hi = upper
    visited_here = {x for x in visited if 1 <= x <= hi}
    n_visited = len(visited_here)
    # Integers 1, 2, …, hi — exactly hi numbers.
    n_missing = hi - n_visited

    label = title or f"all integers 1..{hi}"
    print(f"\n--- Compare visited to {label} ---")
    print(f"Integers in range 1..{hi}: {hi}")
    print(f"Visited within that range (this run): {n_visited}")
    print(f"In range but not visited: {n_missing} ({100.0 * n_missing / hi:.2f}% of the range)")

    if hi > max_scan:
        print(
            f"(Skipping missing-number listing: upper bound {hi} > max_scan={max_scan}. "
            "Raise max_scan or lower upper / max_nodes.)"
        )
        return

    missing_preview_list: list[int] = []
    for x in range(1, hi + 1):
        if x not in visited_here:
            missing_preview_list.append(x)
            if len(missing_preview_list) >= preview_missing:
                break

    if n_missing == 0:
        print("Every integer in 1..upper appears among visited values in that interval.")
    elif missing_preview_list:
        shown = len(missing_preview_list)
        if n_missing <= shown:
            print(f"Missing integers: {missing_preview_list}")
        else:
            extra = n_missing - shown
            print(
                f"First {shown} missing integers (of {n_missing}): "
                f"{missing_preview_list} … (+{extra} more)"
            )


if __name__ == "__main__":
    LIMIT = 1000
    root, bfs_order, nodes = build_inverse_collatz_tree_bfs(max_nodes=LIMIT)
    visited = set(nodes)

    print(f"Inverse Collatz tree from 1 (BFS, first {LIMIT} nodes)")
    print("BFS order:", bfs_order)
    print("Last value:", bfs_order[-1] if bfs_order else "N/A")

    # Example: show local structure around small numbers
    print("\nChildren of node 1 (predecessors of 1 in forward Collatz):", [c.value for c in root.children])

    last_bfs = bfs_order[-1]
    mx = max(visited)
    compare_visited_to_integers_1_through(
        visited,
        last_bfs,
        title=f"1..{last_bfs} (last value in BFS order)",
    )
    if mx != last_bfs:
        print(
            f"\nNote: max(visited)={mx} is larger than the last BFS value ({last_bfs}); "
            "the tree already contains bigger numbers discovered earlier."
        )
        compare_visited_to_integers_1_through(
            visited,
            mx,
            title=f"1..{mx} (max visited value; range can be huge)",
        )

compare_visited_to_integers_1_through(visited, 5000, title="1..5000")
