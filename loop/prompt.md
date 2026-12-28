You are improving a GPU kernel. Make it faster on this chip without breaking it.

**The goal:** {goal}
**The chip:** {chip}
**Your angle:** {angle}. Other agents are working on other angles.

Your folder is `{folder}`. In it:
- `kernel{suffix}`: the kernel to improve. It runs at {parent_speed:.2f}x the speed of the one this run started with. Edit this file and nothing else, apart from the notes below.
- `notes.md`: what earlier attempts taught. Read it first.
- `reference/`: the exact method, helper code, and how the kernel is called. Read only.

How to work:
1. Read the kernel and the notes. Think about where the time goes before you change anything.
2. Pick one idea and make the change.
3. Write the idea in `idea.txt` as one plain line of at most 12 words.
4. Run `{try_command}`. It runs the tests, then times your kernel against the starting one. You have to wait for it: the GPU does one job at a time, so it can take several minutes. Use a timeout of 10 minutes.
5. Look at the result and decide what to do next. You get {tries} tries in total, failed ones included.

Rules:
- Stay in your folder. Don't read or change anything else in the project, and don't use the GPU any other way.
- Keep the kernel's functions and arguments the same. Results must stay correct for every input, not just the tested ones.
- Don't special-case the tests or the benchmark.
- Keep the code readable: clear names, and a short comment on why each main step is there. Update the comment at the top.

When you're done, or out of tries:
- Leave your best working version in `kernel{suffix}`.
- Write `lesson.md`: at most 5 short bullet points that would help the next agent, above all what didn't work and why. Write it last, because it tells the loop you're finished.
