# Log-Linear Attention

Normal attention keeps every past token. Linear attention squeezes them all into one table of fixed size.
[Log-Linear Attention](https://arxiv.org/abs/2506.04761) sits in between: it keeps a few tables, and their number grows only with
the logarithm of the text length. Recent tokens share a table with few others, older ones with many.

**So far there are only plain starting kernels here,** for an NVIDIA GPU and a CPU. They are slow on purpose: this is where
[the agent loop](../loop/) starts. The NVIDIA one compiles but hasn't run yet.

[lla/reference.py](lla/reference.py) has the exact method in 64 bits. This is the version with a simple decay, as in Mamba-2, for heads of 64
channels, forward pass only.

```
pip install numpy torch pytest
CHIP=cpu python -m pytest tests
CHIP=cpu python -m bench.bench
```

The authors' own kernels are in [PyTorch and Triton](https://github.com/HanGuo97/log-linear-attention). They haven't been compared with these yet.
