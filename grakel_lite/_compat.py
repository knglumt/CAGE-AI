"""Small stand-ins for what the original GraKeL gets from `six` and its compiled extensions."""
import itertools


def iteritems(d):
    return iter(d.items())


def itervalues(d):
    return iter(d.values())


def k_to_ij_triangular(k, dim):
    """Index k of the upper triangle (diagonal included, row by row) -> (i, j)."""
    i = 0
    while k >= dim - i:
        k -= dim - i
        i += 1
    return i, i + k


def k_to_ij_rectangular(k, dim):
    return k // dim, k % dim


class SmallGraph:
    """Directed graph on a few nodes with an isomorphism test (replaces the compiled `bliss` graph).

    Isomorphism classes are decided by the canonical form: the smallest adjacency bit-string over all node
    permutations (graphlets here have 3..5 nodes, so at most 120 permutations).
    """

    def __init__(self, n, edges):
        self.n = n
        e = set(edges)
        best = None
        for perm in itertools.permutations(range(n)):
            key = tuple(sorted((perm[a], perm[b]) for a, b in e))
            if best is None or key < best:
                best = key
        self.key = (n, best)

    def isomorphic(self, other):
        return self.key == other.key
