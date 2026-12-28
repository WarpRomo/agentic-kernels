# Working on this kernel

- A new idea is a new file, `kernels/<chip>/v<N>_<idea>`. Leave old versions alone.
- Run `python -m pytest --impl v<N>` before timing anything.
- Try settings without editing: `python -m bench.bench --impl v3 v3:N=32,WARPS=6`.
- Run one benchmark at a time, with nothing else on the GPU.
- Never edit the reference, tests or benchmark to make a kernel look better.
- Write down every attempt in `LOG.md`, above all the ones that failed.
- When you tune a new version, give the old one the same tuning before comparing them.
