from bench.bench import groups, turn


def test_waking_up_is_not_timed():
    """After a slow kernel on one core, the other cores sleep. The first calls then measure that."""
    calls = iter([6.0, 5.0, 4.0, 3.0, 2.5] + [1.0] * 100)
    assert turn(lambda: next(calls)) == 1.0


def test_a_short_kernel_runs_many_times_and_a_slow_one_once():
    calls = []
    assert turn(lambda: calls.append(1) or 1.0) == 1.0 and len(calls) == 70
    calls.clear()
    assert turn(lambda: calls.append(1) or 1200.0) == 1200.0 and len(calls) == 1
    calls.clear()
    assert turn(lambda: calls.append(1) or 40.0) == 40.0 and len(calls) == 2


def test_much_slower_kernels_take_turns_apart():
    assert groups({"plain": 1400.0, "best": 1.0, "new": 1.2}) == [["plain"], ["best", "new"]]
    assert groups({"plain": 5.0, "best": 1.0}) == [["plain", "best"]]
