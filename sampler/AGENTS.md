# Working on this kernel

- A new idea is a new file, `kernels/topk_topp/v<N>_<idea>.cu` (or `.hip`), with the same `topk_topp`
  entry point. List it in `IMPLEMENTATIONS`. Leave old versions alone.
- Run `python -m pytest --impl v<N>` before timing anything.
- Try settings without editing: `python -m bench.bench --impl v2 v2:CACHE=12,LOADS=8`.
- Run one benchmark at a time, with nothing else on the GPU.
- Never edit `baselines/`, the reference, tests or benchmark to make a kernel look better.
- A row must get the same answer whatever else is in the batch. Add probabilities as integers.
- Write down every attempt in `LOG.md`, above all the ones that failed.
