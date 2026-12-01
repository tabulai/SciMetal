"""Warm, end-to-end benchmarks shared by the SciPy candidate probes."""

import os
import platform
import statistics
import subprocess
import time

import numpy as np
import scipy


def measure(reference_callable, implementation_callable, repeats=5, *, implementation="prototype"):
    """Time completed calls with fresh outputs, alternating execution order."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    cases = (("scipy", reference_callable), (implementation, implementation_callable))
    samples = {name: [] for name, _ in cases}
    for _, function in cases:
        function()
    for i in range(repeats):
        for name, function in (cases if i % 2 == 0 else reversed(cases)):
            start = time.perf_counter_ns()
            result = function()
            elapsed = time.perf_counter_ns() - start
            samples[name].append(elapsed / 1e6)
            del result
    scipy_ms = statistics.median(samples["scipy"])
    implementation_ms = statistics.median(samples[implementation])
    return {
        "scipy_ms": scipy_ms,
        f"{implementation}_ms": implementation_ms,
        "speedup": scipy_ms / implementation_ms,
        "samples_ms": samples,
    }


def environment():
    return {
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "load_average": list(os.getloadavg()),
    }
