You are improving a GPU kernel. Make it faster on this chip without breaking it.

**The goal:** Flash Attention for heads of 128 channels and up to 2,048 tokens. PyTorch (oneDNN) is up to 38% faster there, most of all on short inputs. Heads of 64 channels already win, so don't slow them down.
**The chip:** Intel graphics in a Core Ultra 7 255HX (0x7d67): 64 execution units, 8 threads each or 4 with 256 registers, no matrix units (no XMX). OpenCL, sub-groups of 16.
**Your angle:** registers: fit more rows of Q per thread, or keep the same rows with fewer registers and no spilling. Other agents are working on other angles.

Your folder is `/mnt/c/code/agent-kernels/flash-attention/runs/intel/round1-agent1`. In it:
- `kernel.cl`: the kernel to improve. It runs at 1.00x the speed of the one this run started with. Edit this file and nothing else, apart from the notes below.
- `notes.md`: what earlier attempts taught. Read it first.
- `reference/`: the exact method, helper code, and how the kernel is called. Read only.

How to work:
1. Read the kernel and the notes. Think about where the time goes before you change anything.
2. Pick one idea and make the change.
3. Write the idea in `idea.txt` as one plain line of at most 12 words.
4. Run `python /mnt/c/code/agent-kernels/loop/attempt.py /mnt/c/code/agent-kernels/flash-attention/runs/intel/round1-agent1`. It runs the tests, then times your kernel against the starting one. You have to wait for it: the GPU does one job at a time, so it can take several minutes. Use a timeout of 10 minutes.
5. Look at the result and decide what to do next. You get 4 tries in total, failed ones included.

Rules:
- Stay in your folder. Don't read or change anything else in the project, and don't use the GPU any other way.
- Keep the kernel's functions and arguments the same. Results must stay correct for every input, not just the tested ones.
- Don't special-case the tests or the benchmark.
- Keep the code readable: clear names, and a short comment on why each main step is there. Update the comment at the top.

When you're done, or out of tries:
- Leave your best working version in `kernel.cl`.
- Write `lesson.md`: at most 5 short bullet points that would help the next agent, above all what didn't work and why. Write it last, because it tells the loop you're finished.
