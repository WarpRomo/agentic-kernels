"""Our fastest kernels, called from PyTorch like any other function. See README.md in this folder."""

from agentic_kernels.flash import flash_attention, flash_attention_fits

__all__ = ["flash_attention", "flash_attention_fits"]
