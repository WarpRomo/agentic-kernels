import json
import sys

command, *rest = sys.argv[1:]
if command == "time":
    output, *cases = rest[: rest.index("--")]
    kernels = rest[rest.index("--") + 1 :]
    times = {k: [12 / float(open(k).read().split()[-1])] * 3 for k in kernels}
    results = [dict(case=c, milliseconds=times) for c in cases]
    json.dump(dict(results=results), open(output, "w"))
elif command == "report":
    print("3 registers left")
elif command == "why":
    print("the third step goes wrong")
else:
    text = open(rest[0]).read().strip()
    if command == "hidden" and text == "7":  # right in every test but this one
        sys.exit("7 is unlucky")
    if text == "sick" and command == "check":  # the chip, not the kernel
        print("the chip is not well"), sys.exit(75)
    if text == "broken" and command == "compile" or text == "wrong" and command == "check":
        sys.exit(f"it is {text}")
