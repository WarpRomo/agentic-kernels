# vLLM's top-k/top-p kernel

`topk_topp_triton.py` is an unmodified copy from
[vllm-project/vllm](https://github.com/vllm-project/vllm), Apache-2.0 (see `LICENSE`).

- Path: `vllm/v1/worker/gpu/sample/topk_topp_triton.py`
- Last commit that changed it: `28813522cd95f1b49abcffa2d9a47616b507893e` (Dec 19, 2026)
- Copied: Dec 28, 2026
- SHA-256: `d9d71e34e6539e75ad59027cc0eb5421a5258b0674b40ed8fb68b289821fe8ea`

It is loaded by `agent_kernels/implementations.py`, which supplies stand-ins for the few
vLLM helpers it imports, so the benchmark does not need a vLLM install. Before quoting a
final result, check whether vLLM has changed this file and update the copy.
