"""Our fastest kernels, called from PyTorch like any other function. See README.md in this folder."""

from agentic_kernels.deltanet import gated_deltanet, gated_deltanet_fits
from agentic_kernels.flash import flash_attention, flash_attention_fits
from agentic_kernels.npu import gated_deltanet_npu

__all__ = [
    "flash_attention",
    "flash_attention_fits",
    "gated_deltanet",
    "gated_deltanet_fits",
    "gated_deltanet_npu",
]
