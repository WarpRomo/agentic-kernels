# What each run taught us about the loop

One entry per run or trial, failed ones included: what happened, what it says about the loop, and what we changed. Newest first. What the runs
say about the *kernels* is in each project's LOG.md.

| Run | What we learned about the loop | What changed |
|---|---|---|
| No run: three agents reviewed the loop's code | A kernel that failed the hidden tests could still win, and our list of what agents looked at had holes | A failure rejects the kernel, and the list knows more ways out |
| Gated DeltaNet on an NVIDIA GPU, one agent that could ask about its math | It asked nothing, and its real risk was one that questions can't check: blocks that could wait forever | Hidden tests for this kernel, a token limit that counts what is loaded again, and a person reads how a new kernel waits |
| Flash Attention on a CPU, one agent without help | An agent with nothing from us reached 96% of our best kernel's speed, so this task can't show if help matters | One run with nothing comes first, before any comparison |
| Flash Attention on a CPU, one agent | The idea from another chip worked at once. Our own race was the weak point | Rivals run in their own program, in their best form, on a quiet computer |
| Gated DeltaNet as NPU graphs, 3 agents | The chip's compiler decided more than the agents' ideas | The loop says if a graph is right elsewhere, and names the step that goes wrong |
| Flash Attention, one long run | The first agent found nearly everything. Our tests missed an infinity in the last row | Journal, quick looks and long runs have now been used once. New test |
| Log-Linear Attention, a trial on CPU and GPUs | Large gains on the CPU were mistakes in the timing | Longer turns, an exact copy in every race, a test for threads that hang |

## Three agents reviewed the loop's code (January 1, 2027)

Each started fresh, on Claude Opus 5.6: one for the facts, one for the method, one for the code. None of this changed the result of a run we kept: the best kernels of Flash Attention's long run and of log-linear attention's runs had passed their hidden tests.

- **A kernel that failed the hidden tests stayed the best.** The next agent built on it, and the last message didn't mention it. **Changed:** it can't be the best, and the kernel before it takes its place. Agents read that it's wrong somewhere, not where.
- **A right kernel could still lose to a wrong one in the same round,** because the hidden tests came after it. A later review found this. No saved run was hit. **Changed:** they run as soon as a kernel would become the best.
- **The list of what an agent looked at had holes.** `cat $HOME/...`, `cd "$(dirname ...)"` and a path inside a script got past it. **Changed:** it knows these now. A script can still hide a path, so only a container would be proof.
- **The token limit did nothing if a round's tokens were unknown.** **Changed:** the run then stops and says so.
- **The speed of a new best came from its first start,** and that could be a lucky one. **Changed:** it's the median of its starts.
- **A computer without pytest made every kernel "wrong".** **Changed:** the loop stops and says what is missing.

## Gated DeltaNet on an NVIDIA GPU, one agent that could ask about its math (January 1, 2027)

**The question:** does an agent ask when rounding could go wrong, and does the answer change its kernel? We didn't tell it that rounding was the risk. Two standard texts touched on it: the prompt says what questions are for, and a comment in the starting
kernel says that 16-bit sums are faster.

- **It asked nothing.** It did switch to 16-bit sums at every size, but the kernel's comments already said how large those sums can get. With questions on, agents have now asked one in two rounds. That's too few to say how often they would.
- **Its real risk was of another kind.** Its blocks wait for each other, and could wait forever if the GPU starts them out of order. It said so itself at the end. The questions tool checks formulas, so it couldn't have helped. Our tests couldn't
  show it either: they only see the orders that this GPU happens to use.
- **The kernel got better:** 1.16x in the loop's race. We [changed how blocks share the work by hand](../gated-deltanet/LOG.md#v6-both-steps-at-once), and after that it was 1.10x as fast as the old best and 1.23x as fast as FlashQLA over 12 sizes.
- **Making it safe cost some speed.** With 4 or 16 texts the agent's own version was about level with the old best, and ours is 4 to 8% slower. The PyTorch function uses the old one there.
- **The agent's own first lesson is unsafe as written.** It says to wait for lower numbers, without a way to be sure of the order.

**What changed:**
- This kernel had no hidden tests. Now it has 76, with limits set before the run from what our kernel and two public ones reach. We planted 16-bit faults in copies to see if they're caught. One wasn't at first: rounding the state itself. It is now.
- The loop's `--max-tokens` counted with a number that leaves out most of what is loaded again after waits. In one earlier round it was nearly nine times too low. Now the agent's log counts.
- If a kernel's blocks or threads wait for each other, passing tests isn't enough. Someone has to write down why none can wait forever.

## Flash Attention on a CPU, one agent without help (January 1, 2027)

**The question:** do another chip's kernel and lessons help an agent? We had planned six runs on the CPU, three with the Intel GPU's kernel and lessons and three with nothing. First came one run with nothing, to
see if there was any room for help to show. The rule, set before it: if that run reaches 90% of our best CPU kernel, stop.

- **There was no room.** It [reached 96%](../flash-attention/runs/cpu-alone/), the average of three starts (98, 99 and 91%), each over 16 sizes. Its first try was 18.3x as fast as the plain kernel, and the second brought nothing. So we stopped.
- **It found the same main idea by itself:** two matrix products that keep their sums in registers, over blocks of keys that fit the cache. Our kernel came from an agent that had read the Intel GPU's kernel first.
- **What this says:** this agent didn't need our notes for this kernel on this CPU. Flash Attention is well known, so the agent may have known good versions already. It's one run with help and one without, so it can't say that help never matters, or what
  it saves. The run without help also had fewer tries: two instead of four.
- **Where help could still matter:** where an agent alone falls short, such as a chip with little public code, or a new kind of attention. That has to be checked the same way first.

**What changed:**
- A comparison starts with one run that gets nothing. Here that one round saved six.
- The experiment can now take a finished kernel and its lessons as the source, and run its sides in turns.

## Flash Attention on a CPU, one agent (January 1, 2027)

**The question:** does the whole way work from another chip's kernel and lessons to a CPU kernel that holds up against PyTorch? It was also the first run in which an agent could ask
[agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) about its math.

- **It does.** The first try was 19.7x as fast as the plain kernel, and the second gained about 4% more. The final kernel is [1.7x as fast as PyTorch](../flash-attention/RESULTS.md#cpu). We had planned three rounds and
  stopped after one, because nearly all of the time was already the matrix products themselves. A later agent without the kernel and lessons [came within 4%](../flash-attention/runs/cpu-alone/).
- **Two of eight lessons were used,** and both held: work on several rows at once, and time how many. The rest were mostly about things this chip doesn't have.
- **The question was about a shortcut for the exponential:** is it within 0.0000003? The search found nothing against it in 2,329 inputs, which isn't a proof. It took a second, after eight minutes in line for the
  computer.
- **Our race against PyTorch had to be done again.** Another program was using the computer during the first one, and the race hadn't used the loop's own check for a quiet computer.

**What changed:**
- Short jobs, such as questions and quick timings, don't wait behind a line of long ones.
- Races against a public kernel use the same quiet check as the loop. On a CPU each kernel runs in a program of its own, and we also try the rival's other builds and thread counts.
- A second agent read the finished kernel to find inputs that break it. The kernel held, but our code around it accepted shapes that don't fit. They are refused now, and there is a test for it.

## Gated DeltaNet as OpenVINO graphs on the Intel NPU (December 31, 2026)

**The question:** do lessons written about C kernels on this NPU help an agent that writes graphs for the same chip? Planned: six runs of one
round each, three with eight lessons and three without, 4 tries each. We had written down before the first run how to judge it.

**We stopped after three, and the answer is: not shown, either way.**

| Run | Lessons | Best right graph, compared with the plain one | Right tries |
|---|---|---|---|
| 1 | no | 8.4x | 1 of 4 |
| 2 | yes | 19.6x | 1 of 4 |
| 3 | yes | none | 0 of 4 |

"Helped" needed all three runs with lessons to beat all three without, and run 3 had already ruled that out. Run 2 had all but ruled out the opposite. We
stopped after seeing these results. Our own best graph, written by Claude Code directly, is 1.10x as fast as run 2's over 7 sizes, in three fresh starts.

**What decided the runs was the compiler:**
- **A crash cost all three their first try.** The compiler fails on one multiplication when there are exactly 2 heads. The loop had only compiled for 4 and 16 heads,
  so the crash came up in the tests and counted as a wrong answer. Run 3's first graph passes all 28 tests once 2 heads are run as 4.
- **Right graphs gave wrong answers.** With 16 tokens, five tries are 3 to 17% off on the NPU, and all five are right on the processor. All three
  agents had been told that this compiler can turn right graphs wrong. But nothing told them that it had happened to this one. Run 3 spent three tries rewriting math that was right.
- **A fault became bad advice.** Run 3's agent wrote the lesson "don't trust the block form on this NPU". Blocks are our fastest form. Had the loop passed that on, later agents would have stayed away from it.
- **The cause, seen from outside:** with square matrices, the compiler can hand one step a matrix with its rows and columns swapped. Asked for P times P, it
  calculates P-turned times P. We only know what comes out, not where in the compiler it happens.

**What changed:**
- When answers are wrong, the loop can run a project's `why` command. For NPU graphs, it runs the same graph on the processor. If that's right, it looks for the first step
  that differs on the NPU and names its line in the agent's file.
- The compile check covers 1, 2, 3, 4 and 16 heads. What fails there doesn't use up a try.
- Run 3's lessons are marked `do-not-merge`, so they can't get into a knowledge base. [All three runs are saved](../gated-deltanet/runs/npu-graph/).
- Known faults of a chip's tools are in `chips.toml`, and every agent gets them, whatever else a comparison gives or holds back.
- **For the next comparison:** both sides know the faults, and get enough tries that one crash doesn't decide a run.

## Only tokens had a limit, not running time (January 2, 2027)

We want to compare the loop with one plain agent that has the same tests and the same time on the chip. Before the first run, a fresh agent read both setups and looked for anything unfair.

- **The loop had a limit for tokens and tries, but none for running time.** A comparison "with the same time" would have been wrong. **Changed:** `--minutes` limits the tests and timings of all rounds together. Waiting for a quiet computer is free, and so is a timing that something else spoiled.
- **The prompt didn't say that sums may be added in another order.** The tests always allowed it. **Changed:** it says so now.

## The search for a wrong step on the NPU ran out of time (January 1, 2027)

When an NPU graph gives wrong answers, the loop looks for the step where that starts. It compiled the graph again for every step, in order. On the seven wrong graphs of our first runs it named a step in five, and ran out of time in the other two, at step 74 of 352 and 48 of 258.
**Changed:** it now halves the steps first, tries 2 heads and 1 as well, and then goes back to look for an earlier step. It names a step in six of the seven, in 3 to 87 seconds. The seventh is 0.66% off where we allow 0.6%, which is rounding, and there it now finishes in 24 seconds without naming one.
**It isn't faster on the easy ones:** the five graphs that the old search could name took 4 to 6 seconds with both, one run each. The commit that brought this in says "10 times faster", and that's wrong. The gain is that the long graphs finish.

## A plain sweep beat the agents' tile (January 1, 2027)

**The question:** v4 for the Intel GPU works on 10 rows of Q per thread for 64 channels and 6 for 128. Did the agents choose well?

- **For 64 channels, no.** We timed 4 to 14 rows with everything else the same. 12 rows are 9 to 12% faster than 10 at all four sizes, and an exact copy was off by at most 0.1%. All heights pass every test. **That's from one start.** We ran two more with about the same result, but another program was using the computer during them, so they don't count and we'll repeat them.
- **Why the agents missed it: they never saw a time for 64.** All five sizes that the loop timed on the Intel GPU had 128 channels, for tries and for quick looks. The goal said 64 or 128, but nothing ever showed an agent how fast 64 was. The first agent noticed. [Its journal](../flash-attention/runs/intel-long/journal-round-1.md) calls 10 rows "a guess" and says that 12 would fit. So this doesn't show that agents are worse at picking a number than a sweep.
- **For 128 channels with a causal mask, the agents win.** They let a thread read Q again for every block. In the same one start, that's about 5% faster than the best height of the sweep, and no sweep over one number finds it.

**Changed:** the Intel task now times both widths, so its later runs can't be compared with these by their scores. The guide for new kernels says that every kind of input named in the goal needs a size. A quick look can also time up to six values of one number at once, and the prompt tells agents to do that before their last try. No agent has used it yet.

## Flash Attention on the Intel GPU, one long run from the plain kernel (December 31, 2026)

**The question:** how far do agents get without our fast kernels and lessons, when each has more tries, quick looks and a journal for the next?

- **The first agent reached 18.9x the plain kernel, the second 19.2x.** The result is level with our best kernel until then. We had planned 8 rounds and
  stopped after 2, so we can't say what later rounds would have brought.
- **Quick looks were used a lot:** 34 of 40, by both agents. The second used them to drop a faster idea that gave wrong answers for infinities, before it cost a try.
- **Looks don't check answers.** An agent built its own check because of that.
- **All our tests passed, and the kernel still had a fault:** an infinity in the last row of V came out as NaN when the length isn't a multiple of 16. We found it only when we followed up an agent's remark
  about infinities.

**What changed:** a test for an infinity in the last row, on every chip. **Still open:** looks that can also check answers.

## Log-Linear Attention, a trial of the loop on a CPU and two GPUs (December 30, 2026)

This was to try out the loop, not to compare anything. [Every change that came out of it](README.md#what-the-loop-checks) is in the loop's README.

- **Gains on the CPU were mistakes in the timing.** The loop had added up 3.4x in one run. An exact copy of a kernel came out anywhere from 0.86x to 1.19x as fast, because the other
  cores went to sleep while the plain kernel ran. **Changed:** a turn lasts at least 50 ms, slow kernels take theirs apart, and a new best must beat the best one by more than its exact copy does.
- **Three kernels passed every test and then hung.** Their threads waited for each other forever. **Changed:** a test that calls a kernel for a while, also with more threads than cores.
- **Lessons from false gains are worse than none.** **Changed:** a run marked as wrong can't get into the knowledge base.

## Before that

[The first runs](../gated-deltanet/runs/first/) gave Gated DeltaNet v5 for the NVIDIA GPU and [Flash Attention v3](../flash-attention/runs/intel/) for the Intel GPU, in December 2026. They
were made before the loop had a knowledge base, and their lessons were added later.
