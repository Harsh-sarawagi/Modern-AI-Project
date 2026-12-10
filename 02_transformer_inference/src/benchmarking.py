"""Extracted unchanged from original notebook cells 14 (zero-based).
See docs/known_issues.md before interpreting results.
"""
import time

def timeit(fn, runs=2, warmup=True):
    if warmup:
        fn()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return sum(times) / len(times)
