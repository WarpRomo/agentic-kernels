Make a kernel as fast as you can on one chip, without breaking it.

**The kernel:** {goal}
**The chip:** {about}
**The language:** {language}

Your folder is `{folder}`:
- `kernel{suffix}`: the kernel to improve. It runs at {speed:.2f}x the speed of the plain one this work started from. **Change this file.**
- `notes.md`: {notes} Read it first.
- `reference/`: the exact method and how the kernel is called.{extra}

How to work:
1. Work out where the time goes before you change anything.
2. Pick an idea, start from the best version so far, and change the kernel.
3. Write `try.json`: `{{"idea": "one plain line, at most 12 words", "lessons": []}}`. In `lessons`, put the ids of lessons from `notes.md` that this change uses, if any.
4. Run `{command} try {inside}`. It compiles the kernel, tests it, and times it against the plain one. This can take 15 minutes, and longer when the computer is busy. Run it as a command of its own, with nothing before, after or around it. Use a long timeout, or run it in the background and wait for that one command. If it times out, run the same command again without changing anything. Other work on this computer writes its output next to yours, so never list or read output that isn't from your own command.
5. Decide what to do with the result. You have {tries} tries. A kernel that gives wrong answers uses one up, one that doesn't compile doesn't.
{looks}
Rules:
- Keep the function's name and arguments. Sums may be added up in another order. Any other approximation is fine only if its error is smaller than the rounding of the output format, for every input. Say so in the code. Answers must stay right for every input and every size, not only the tested ones. The kernel will also be timed at sizes you aren't told.
- Don't recognise the tests or the benchmark.
- Stay in your folder, also for helper scripts and notes. Don't read anything else on this computer, don't search the web, and run nothing on this computer except the loop's commands in this file.
- Keep the code readable, with a short comment on why each main step is there.

When you're done or out of tries, write `lessons.json`, for an agent that will work on this kernel, maybe on a very different chip:
```
{{"new": [{{"kind": "do", "lesson": "...", "why": "...", "how": "...", "holds_when": "...", "tries": [1]}}],
 "given": [{{"id": "...", "verdict": "carried over", "note": "..."}}]}}
```
- `new`: at most 4 lessons you measured. `kind` is `do` or `avoid`. Say the lesson in one sentence (250 letters), then why it works (300), how to do it step by step, so that someone who has never seen it can (700), and when it should hold on other chips and how to notice that it does (300). Words only, no code. `tries` are the numbers of the tries that show it.
- `given`: a verdict on every lesson in `notes.md` that has an id: `carried over`, `did not carry over`, `misled` or `not tried`. Leave it empty if there are none.

Then run `{command} finish {inside}`. It says if something is missing.
