import json
import sys

command, *rest = sys.argv[1:]
if command == "time":
    output, *cases = rest[: rest.index("--")]
    kernels = rest[rest.index("--") + 1 :]
    times = {k: [12 / float(open(k).read())] * 3 for k in kernels}
    results = [dict(case=c, milliseconds=times) for c in cases]
    json.dump(dict(results=results), open(output, "w"))
else:
    text = open(rest[0]).read().strip()
    if text == "broken" and command == "compile" or text == "wrong" and command == "check":
        sys.exit(f"it is {text}")
