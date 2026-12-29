"""A call gives the same bits before the GPU's selection kernels are compiled, on the CPU, and after, on the GPU."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scimetal import _native

PROGRAM = """
import time, warnings
warnings.filterwarnings("ignore")
import numpy as np, scimetal, scimetal.ndimage as nd

rng = np.random.default_rng(5)
plain = rng.standard_normal((1536, 1792)) * 100
nans, huge = plain.copy(), plain.copy()
nans[rng.integers(0, 1536, 500), rng.integers(0, 1792, 500)] = np.nan
huge[3, 3] = 1e39
disk = np.hypot(*np.mgrid[-6:7, -6:7]) <= 6.3
calls = {
    "percentile": lambda x: nd.percentile_filter(x, 31, size=(5, 7)),
    "rank, constant border": lambda x: nd.rank_filter(x, 9, size=(6, 5), mode="constant", cval=0.1),
    "to integers": lambda x: nd.percentile_filter(x, 40, size=(7, 5), output=np.int32),
    "largest": lambda x: nd.maximum_filter(x, footprint=disk),
    "opening": lambda x: nd.grey_opening(x, footprint=disk[1:-1, 1:-1]),
}
moved = 0
for name, call in calls.items():
    inputs = {"plain": plain, "single": plain.astype(np.float32), "nans": nans, "huge": huge}
    before = {}
    for kind, x in inputs.items():
        before[kind] = call(x).copy(), scimetal.last_route().engine
    end = time.monotonic() + 5
    while scimetal.last_route().engine != "gpu" and time.monotonic() < end:
        time.sleep(0.05)
        call(plain)
    for kind, x in inputs.items():
        after = call(x)
        moved += (before[kind][1], scimetal.last_route().engine) == ("cpu", "gpu")
        assert after.tobytes() == before[kind][0].tobytes(), (name, kind, before[kind][1], scimetal.last_route().engine)
print("moved", moved)
"""


@pytest.mark.skipif(not _native.has_metal(), reason="requires a Metal GPU build")
def test_results_do_not_depend_on_compilation():
    env = dict(os.environ)
    if not env.get("SCIMETAL_TEST_INSTALLED"):
        source = str(Path(_native.__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH"))))
    run = subprocess.run([sys.executable, "-c", PROGRAM], capture_output=True, text=True, timeout=240, env=env)
    assert run.returncode == 0, run.stderr[-3000:]
    if run.stdout.strip() == "moved 0":
        pytest.skip("the kernels were ready at once")
