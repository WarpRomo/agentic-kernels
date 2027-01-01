# What the agents tried

24 attempts, 1 failed. Speeds are compared with the kernel the run started from, in quick timings.

To run one of these files that has no `// ROWS` line, add `// ROWS 64:7 128:5`. That was the default at the time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="attempts-dark.svg">
  <img alt="Speed of every attempt" src="attempts-light.svg" width="600">
</picture>

| # | Round | Agent | Idea | Result |
|---:|---:|---:|---|---|
| 1 | 1 | 1 | Reload Q for every tile, so more rows fit in registers | **[1.181x](attempts/round1-agent1-1.cl), new best** |
| 2 | 1 | 3 | Read K and V in 256-byte blocks instead of 32-byte ones | **[1.373x](attempts/round1-agent3-1.cl), new best** |
| 3 | 1 | 1 | Reload Q per tile at 128 channels, with 9 rows | [1.263x](attempts/round1-agent1-2.cl) |
| 4 | 1 | 3 | 256-byte reads, plus 6 rows of Q for 128 channels | [1.113x](attempts/round1-agent3-2.cl) |
| 5 | 1 | 2 | Read K and V 256 bytes per message; transpose K in blocks | [failed the tests](attempts/round1-agent2-1.cl) |
| 6 | 1 | 1 | Reload Q per tile at 128 channels, with 10 rows | [1.284x](attempts/round1-agent1-3.cl) |
| 7 | 1 | 2 | Read K and V 256 bytes per message; transpose K in blocks | **[1.609x](attempts/round1-agent2-2.cl), new best** |
| 8 | 1 | 1 | 10 rows, and read a whole row of V at once | [1.262x](attempts/round1-agent1-4.cl) |
| 9 | 1 | 3 | 256-byte reads; reread Q per tile to fit 8 rows | [1.276x](attempts/round1-agent3-3.cl) |
| 10 | 1 | 2 | Six rows per sub-group at 128 channels, now that reads are merged | [1.263x](attempts/round1-agent2-3.cl) |
| 11 | 1 | 3 | 256-byte reads; widen FP16 Q late to fit 6 rows | [1.363x](attempts/round1-agent3-4.cl) |
| 12 | 1 | 2 | Merged reads, block transpose, and widening Q 16 channels at once | **[1.617x](attempts/round1-agent2-4.cl), new best** |
| 13 | 2 | 1 | Reread Q per tile, one total per row, 10 rows at 128 channels | [1.518x](attempts/round2-agent1-1.cl) |
| 14 | 2 | 2 | Request each block of K and V while multiplying the previous one | [1.558x](attempts/round2-agent2-1.cl) |
| 15 | 2 | 1 | Keep FP16 Q, widen late, one total per row, 7 rows | [1.527x](attempts/round2-agent1-2.cl) |
| 16 | 2 | 3 | 512-byte reads of K and V, and block-wise packing | **[1.716x](attempts/round2-agent3-1.cl), new best** |
| 17 | 2 | 2 | Fetch Q per tile in one message, so 8 rows fit | [1.501x](attempts/round2-agent2-2.cl) |
| 18 | 2 | 1 | 512-byte reads of K and V, late widening of Q, 6 rows | [1.573x](attempts/round2-agent1-3.cl) |
| 19 | 2 | 2 | Fetch Q per tile in one message, with 7 rows | [1.563x](attempts/round2-agent2-3.cl) |
| 20 | 2 | 3 | Q and output take turns in registers, so 9 rows fit | [0.609x](attempts/round2-agent3-2.cl) |
| 21 | 2 | 1 | 512-byte reads of K and V, late widening of Q, 5 rows | [1.533x](attempts/round2-agent1-4.cl) |
| 22 | 2 | 2 | Keep K and V as channel pairs, so widening to FP32 is cheaper | [1.565x](attempts/round2-agent2-4.cl) |
| 23 | 2 | 3 | Request each block of K and V one step early | [0.777x](attempts/round2-agent3-3.cl) |
| 24 | 2 | 3 | Read one step early, with Q kept FP16 to free registers | [1.679x](attempts/round2-agent3-4.cl) |

The laptop was shut down during round 2, on Dec 28, 2026 at about 6:02. Agent 2 had finished its 4 tries and only had its lessons left to write. Agent 3 had finished 2 of 4, and did the other 2 after the restart. No attempt was lost or repeated, and none is counted as failed because of it.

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
