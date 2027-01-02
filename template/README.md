# Template for a new kernel

A small, complete project: multiply a matrix by a vector, in plain C++. It runs as it is, so you can see the loop accept it before
you change anything:

```
python loop/loop.py setup template cpu
```

## Add a kernel

Copy this folder, then replace one part after the other. `setup` with your folder's name says what is still missing.

1. **[job/reference.py](job/reference.py):** the exact answer in 64 bits, written so simply that nobody can doubt it, and the inputs.
2. **[kernels/cpu/v0_plain.cpp](kernels/cpu/v0_plain.cpp):** the starting kernel. Correct and simple matters, fast doesn't.
3. **[job/run.py](job/run.py):** compiles a kernel and calls it with your arguments.
4. **[tests/test_kernel.py](tests/test_kernel.py):** agents will find every gap here, so test what they could get wrong: size 1, odd sizes, sizes next to a
   multiple of a vector, zeros, huge numbers, NaN, writing past the end, and the same answer twice. Set the limit from the error of a version you trust.
5. **[job/stress.py](job/stress.py):** for threads that wait for each other. Kernels have passed all tests and then hung in the timing.
6. **[bench.py](bench.py):** times kernels in turns. Keep `turn` and `groups` on a CPU. Without them we got gains that weren't there.
7. **[task.toml](task.toml):** what the agent is told, the commands, the sizes. Every kind of input that the goal names needs a size in `cases`, or no agent ever sees how fast it is. Keep a few sizes in `new_cases`: agents never hear about
   them, and only the experiment's final race uses them. A folder of tests named in `hidden` works the same way, and runs on each new best kernel.

Then race a *fast* kernel against an exact copy of itself. How far apart they come out is the smallest gain you can trust.

## Add a chip

1. A section in [chips.toml](../chips.toml). `about` is all that agents know about the chip: number of cores, vector registers, memory sizes, and what it
   doesn't have. Only write what you have checked.
2. A section with the same name in the project's `task.toml`, with a plain starting kernel in the chip's language that passes the tests.
3. A way to run it. `CHIP`, from `env` in chips.toml, tells the project's Python code which chip is meant.
4. `python loop/loop.py setup <project> <chip>` until it says `ready`.

If a faulty kernel can crash the chip or its driver, run it somewhere safe first, as part of `compile`.
[The NPU's guard](../gated-deltanet/kernels/npu/#is-it-safe) is an example.
A command that ends with code 75 stops the run until someone has looked at the chip.
