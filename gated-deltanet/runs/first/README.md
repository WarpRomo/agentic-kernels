# What the agents tried

24 attempts, 5 failed. Speeds are compared with the kernel the run started from, in quick timings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="attempts-dark.svg">
  <img alt="Speed of every attempt" src="attempts-light.svg" width="600">
</picture>

| # | Round | Agent | Idea | Result |
|---:|---:|---:|---|---|
| 1 | 1 | 3 | Keep S, R and X in registers by working on their transposes | **[1.013x](attempts/round1-agent3-1.cu), new best** |
| 2 | 1 | 1 | Keep the state in registers on its side; load K and Q once | [failed the tests](attempts/round1-agent1-1.cu) |
| 3 | 1 | 2 | Rotate four shared memory pages so three blocks fit per SM | [0.996x](attempts/round1-agent2-1.cu) |
| 4 | 1 | 1 | Keep the state in registers on its side; load K and Q once | [0.872x](attempts/round1-agent1-2.cu) |
| 5 | 1 | 2 | Four rotating pages plus a register cap: three blocks per SM | [0.959x](attempts/round1-agent2-2.cu) |
| 6 | 1 | 3 | One pass: link tokens inside the stream, state in registers, two 16x16 inverses | [failed the tests](attempts/round1-agent3-2.cu) |
| 7 | 1 | 3 | One pass: link tokens inside the stream, state in registers, two 16x16 inverses | [failed the tests](attempts/round1-agent3-3.cu) |
| 8 | 1 | 3 | One pass: link tokens inside the stream, state stays in registers | [0.779x](attempts/round1-agent3-4.cu) |
| 9 | 1 | 1 | State in registers, one block per head, and Q read only once | [failed the tests](attempts/round1-agent1-3.cu) |
| 10 | 1 | 2 | Step 1 skips Q; step 2 builds the Q-K products itself | [failed the tests](attempts/round1-agent2-3.cu) |
| 11 | 1 | 1 | State in registers, one block per head, and Q read only once | [0.972x](attempts/round1-agent1-4.cu) |
| 12 | 1 | 2 | Step 1 skips Q; step 2 makes Mix between its own barriers | [0.951x](attempts/round1-agent2-4.cu) |
| 13 | 2 | 1 | Work in windows so step 2 finds K and Q in L2 | [0.852x](attempts/round2-agent1-1.cu) |
| 14 | 2 | 3 | Step 1: invert by 16x16 halves, skip the empty triangle, cheaper exponentials | **[1.019x](attempts/round2-agent3-1.cu), new best** |
| 15 | 2 | 1 | Prefetch V through shared memory; write out in full 32-byte pieces | **[1.030x](attempts/round2-agent1-2.cu), new best** |
| 16 | 2 | 2 | Cut slices into parts so every launch fills all SMs evenly | [0.978x](attempts/round2-agent2-1.cu) |
| 17 | 2 | 1 | Prefetch the chunk after next into L2 | [0.965x](attempts/round2-agent1-3.cu) |
| 18 | 2 | 2 | Alternate both steps on short windows that stay in L2 cache | [0.801x](attempts/round2-agent2-2.cu) |
| 19 | 2 | 1 | Also pack Fix and Mix and write them in full pieces | [1.023x](attempts/round2-agent1-4.cu) |
| 20 | 2 | 3 | One pass: two warps prepare the next chunk while eight stream this one | [0.719x](attempts/round2-agent3-2.cu) |
| 21 | 2 | 2 | Request V and Q early so no chunk waits for memory | [0.959x](attempts/round2-agent2-3.cu) |
| 22 | 2 | 2 | Step 1 reads Q into registers, so more blocks overlap per SM | [1.026x](attempts/round2-agent2-4.cu) |
| 23 | 2 | 3 | Three big products in scaled FP16 with 16-bit sums, twice the mma speed | [0.981x](attempts/round2-agent3-3.cu) |
| 24 | 2 | 3 | FP16 with 16-bit sums when few blocks per SM, else BF16 | **[1.041x](attempts/round2-agent3-4.cu), new best** |

## What each agent learned

- [Round 1, agent 1](round1-agent1/lesson.md)
- [Round 1, agent 2](round1-agent2/lesson.md)
- [Round 1, agent 3](round1-agent3/lesson.md)
- [Round 2, agent 1](round2-agent1/lesson.md)
- [Round 2, agent 2](round2-agent2/lesson.md)
- [Round 2, agent 3](round2-agent3/lesson.md)

`attempts.jsonl` has every result per test, and `attempts/` has the code. The agents' work folders
also held their instructions and copies of project files.
Those are left out here.
