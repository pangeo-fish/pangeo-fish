import subprocess
import sys
import textwrap

import numpy as np

from pangeo_fish import diff

SCRIPT = textwrap.dedent("""
    import numba, numpy as np, sys, warnings

    real_njit = numba.njit

    def refuse(*args, **kwargs):
        def apply(func):
            if kwargs.get("cache"):
                raise RuntimeError("cannot cache function 'f': no locator available")
            return real_njit(*args, **kwargs)(func)
        return apply

    real_gu = numba.guvectorize

    def refuse_gu(*args, **kwargs):
        def apply(func):
            if kwargs.get("cache"):
                raise RuntimeError("cannot cache function 'f': no locator available")
            return real_gu(*args, **kwargs)(func)
        return apply

    numba.njit = refuse
    numba.guvectorize = refuse_gu
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from pangeo_fish import diff
    bad = [
        str(w.message)
        for w in caught
        if "cache" in str(w.message).lower()
        or "locator" in str(w.message).lower()
        or w.filename.endswith("pangeo_fish/diff.py")
    ]
    assert not bad, bad

    rng = np.random.default_rng(0)
    z = np.sort(rng.uniform(0, 100, 8))
    out = diff._diff_z(
        rng.normal(size=8), z, rng.normal(size=3), np.array([5.0, 20.0, 50.0])
    )
    np.save(sys.argv[1], out)
    """)


def test_import_without_numba_cache_locator(tmp_path):
    out = tmp_path / "out.npy"
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(out)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    rng = np.random.default_rng(0)
    z = np.sort(rng.uniform(0, 100, 8))
    expected = diff._diff_z(
        rng.normal(size=8), z, rng.normal(size=3), np.array([5.0, 20.0, 50.0])
    )
    np.testing.assert_allclose(np.load(out), expected)
