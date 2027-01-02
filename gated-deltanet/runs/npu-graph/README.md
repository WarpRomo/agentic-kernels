# Three agents write NPU graphs, with and without lessons

**Three of the six planned runs were done, and they can't show if lessons help.** What they taught us about the loop is in [LEARNED.md](../../../loop/LEARNED.md). The graphs are kept because
they show which right graphs the NPU's compiler gets wrong.

Each run is one new agent with 4 tries and 8 quick looks, starting from [the plain graph](../../kernels/npu-graph/v0_plain.py). Runs 2 and 3 also got [the eight lessons](../npu/lessons.json)
that agents had written about C kernels on the same NPU's small cores. We planned six runs and stopped after three, once we had seen their results.

| Run | Lessons | Tokens | Best right graph, compared with the plain one | How much faster our best graph is, over 7 sizes |
|---:|---|---:|---:|---:|
| 1 | no | 65,122 | 8.4x | 2.67x |
| 2 | yes | 102,992 | 19.6x | 1.10x |
| 3 | yes | 89,669 | none | not raced |

The tokens are as our coding agent reported them, which is too low: later rounds were counted from the log and used at least 160,000.

"Compared with the plain one" is from the loop's own timing at the three sizes the agents knew. The last column is a separate race against [v1_blocks.py](../../kernels/npu-graph/v1_blocks.py), which Claude Code
wrote directly: the geometric mean over those three sizes and four others, in three fresh starts. An exact copy of the same graph came out within 2%.

| Run | Try | Idea | On the NPU | On the processor |
|---:|---:|---|---|---|
| 1 | 1 | Chunks of 64 tokens via triangular inverse, four chunks per run | [doesn't compile for 2 heads](run-1/attempts/01.py) | not checked |
| 1 | 2 | Chunks via triangular inverse, heads filled up to multiples of 4 | [wrong: 3.2% off](run-1/attempts/02.py) | right |
| 1 | 3 | Inverse without shared MatMul and Add inputs, plus one Newton step | [**8.39x**](run-1/attempts/03.py) | |
| 1 | 4 | Chunks of 128 tokens, runs of 512, four heads at a time | [wrong: 71.5% off](run-1/attempts/04.py) | right |
| 2 | 1 | Blocks of 64 tokens: masked block inverse, then two MatMuls per block | [doesn't compile for 2 heads](run-2/attempts/01.py) | not checked |
| 2 | 2 | Blocks of 64; rows scaled as channels so matrix hardware multiplies | [wrong: 14.5% off](run-2/attempts/02.py) | right |
| 2 | 3 | Doubling inverse without adding a matrix that also feeds a MatMul | [**19.64x**](run-2/attempts/03.py) | |
| 2 | 4 | Small cores scale rows; last inverse round only multiplies halves | [wrong: 0.7% off](run-2/attempts/04.py) | right |
| 3 | 1 | Whole blocks of 128 tokens as matmuls, with a triangular inverse by doubling | [doesn't compile for 2 heads. Right once those run as 4](run-3/attempts/01.py) | not checked |
| 3 | 2 | Blocks of 128 tokens as matmuls, heads filled up to 4 | [wrong: 0.8% off](run-3/attempts/02.py) | right |
| 3 | 3 | Blocks of 128 tokens as matmuls, small part only through the inverse | [wrong: 11.8% off](run-3/attempts/03.py) | right |
| 3 | 4 | Same blocks, no result shared by a matmul and a sum | [wrong: 12.2% off](run-3/attempts/04.py) | right |

The limit in the tests is 0.6%. "Right on the processor" means that the same file passes all 28 tests there.

**One lesson of run 3 doesn't hold.** It says not to trust blocks on this NPU. Blocks are the fastest form we know here, and what that agent saw were the compiler's faults. That run's lessons stay out of any knowledge base
([do-not-merge.txt](run-3/do-not-merge.txt)).
