"""The reference and the checker, against answers worked out by hand."""

import pytest
import torch

from agent_kernels.reference import check, reference

INF = float("inf")


def rows(*values):
    return torch.tensor(values, dtype=torch.float32)


def logits_for(*probabilities):
    return rows(probabilities).log()


@pytest.fixture(autouse=True)
def gpu():
    """These run on the CPU."""


def kept(logits, k=None, p=None):
    k = None if k is None else torch.tensor([k], dtype=torch.int32)
    p = None if p is None else torch.tensor([p])
    return (reference(logits, k, p)[0] > -INF).nonzero()[:, 0].tolist()


def test_by_hand():
    x = logits_for(0.1, 0.5, 0.15, 0.25)
    assert kept(x, k=2) == [1, 3]
    assert kept(x, p=0.4) == [1]
    assert kept(x, p=0.6) == [1, 3]
    assert kept(x, p=0.8) == [1, 2, 3]
    # After top-k 2 the two survivors have shares 2/3 and 1/3.
    assert kept(x, k=2, p=0.6) == [1]
    assert kept(x, k=2, p=0.7) == [1, 3]


def test_ties_and_edges():
    assert kept(rows([1, 2, 2, 2]), k=2) == [1, 2]
    assert kept(rows([-0.0, 0.0, -1]), k=1) == [0]
    assert kept(rows([1, 2, 3]), p=0.0) == [2]
    assert kept(rows([1, 2, 3]), p=1.0) == [0, 1, 2]
    assert kept(rows([-INF, 5, -INF]), k=2) == [1]
    assert kept(rows([float("nan"), 5, 4]), k=1) == [1]


def test_checker_rejects_wrong_answers():
    x = logits_for(0.1, 0.5, 0.15, 0.25)
    k, p = torch.tensor([3], dtype=torch.int32), torch.tensor([0.6])
    good = reference(x, k, p)
    check(x, good, k, p)
    for change in (
        lambda y: y.fill_(-INF),  # nothing kept
        lambda y: y.copy_(x),  # nothing dropped
        lambda y: y.mul_(0.5),  # values changed
        lambda y: y[0].__setitem__(3, -INF),  # one token too few
        lambda y: y[0].__setitem__(2, x[0, 2]),  # one token too many
        lambda y: y[0].__setitem__(0, x[0, 0]),  # skips a better token
    ):
        bad = good.clone()
        change(bad)
        with pytest.raises(AssertionError):
            check(x, bad, k, p)
