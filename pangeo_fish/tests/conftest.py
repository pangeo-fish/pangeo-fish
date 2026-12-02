"""Test setup shared by every test file."""

import atexit
import os
import shutil
import tempfile

# healpix-analyse keeps a geometry cache on disk (default ``~/.cache/healpixconv``,
# or the directory in ``HEALPIXCONV_CACHE``). It stores the weights in float32 under
# a key that ignores the dtype, so a float64 layer built on a warm cache gets
# weights that differ from a cold build (about 4e-6): the golden values of
# ``test_sigma_km.py`` hold only for a cold cache, and a float32 build earlier in
# the same process would fill it. The tests must neither read nor write the cache
# of the user. The variable is read once, when ``healpix_analyse`` is imported, so
# it is set here, before any test module imports it, to a path below a regular
# file: the library cannot create the directory, treats that as "no cache" and
# computes everything cold. (A per-test directory is not possible: the library
# binds it at import time.)
_blocker = tempfile.mkdtemp(prefix="healpixconv-off-")
_marker = os.path.join(_blocker, "file")
open(_marker, "w").close()
os.environ["HEALPIXCONV_CACHE"] = os.path.join(_marker, "cache")
atexit.register(shutil.rmtree, _blocker, ignore_errors=True)
