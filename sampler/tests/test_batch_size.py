"""A row's answer should not depend on which other rows are in the batch.

vLLM's kernel does not promise this (vllm-project/vllm issue 71701), so this test covers
only the kernels here. It is a feature worth keeping as they get faster."""

import torch

from agent_kernels.implementations import IMPLEMENTATIONS
from agent_kernels.inputs import make_logits, make_param


def test_batch_size_does_not_change_a_row():
    run = IMPLEMENTATIONS["v0"]
    source = make_logits("zipf", 64, 154880, seed=6)
    p = make_param(0.9, 64, torch.float32)
    together = run(source.clone(), None, p)
    for rows in (1, 7, 33):
        assert torch.equal(run(source[:rows].clone(), None, p[:rows]), together[:rows])
