# Working in this repo

- Add a new version as a new file, `kernels/topk_topp/v<N>_<idea>.hip`, with the same
  `topk_topp` entry point. List it in `IMPLEMENTATIONS`. Leave old versions alone.
- Run `python -m pytest --impl <name>` before timing anything.
- Do not edit `baselines/`, `agent_kernels/reference.py`, `tests/` or `bench/` to make a
  kernel look better. If one of them is wrong, say so and stop.
- Only an MI300X run counts as an MI300X result.
- Save every result you quote with `bench.bench --output`, and say where the kernel is slower.
- `v0` gives a row the same answer whatever else is in the batch. Keep that if you can, by
  adding probabilities as integers.
