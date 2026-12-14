import sys
import types

import pytest

from pangeo_fish import helpers


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "slurm",
        "dask-jobqueue:spec.yaml",
        "http://127.0.0.1:8786",
        "tcp://nowhere",
        3,
    ],
)
def test_create_cluster_rejects_unknown_specs(spec):
    with pytest.raises(ValueError, match="dask-hpcconfig"):
        helpers.create_cluster(spec)


def test_create_cluster_scheduler_address_cannot_be_scaled():
    with pytest.raises(ValueError, match="scheduler address"):
        helpers.create_cluster("tcp://127.0.0.1:8786", scale=2)


def test_create_cluster_scheduler_address_returns_a_client(monkeypatch):
    import distributed

    calls = []

    class FakeClient:
        def __init__(self, address, **kwargs):
            calls.append((address, kwargs))

    monkeypatch.setattr(distributed, "Client", FakeClient)

    client = helpers.create_cluster("tcp://127.0.0.1:8786", additional_kwargs={"a": 1})

    assert isinstance(client, FakeClient)
    assert calls == [("tcp://127.0.0.1:8786", {"a": 1})]


@pytest.mark.parametrize(
    "scale, expected", [(3, ((3,), {})), ({"n": 2}, ((), {"n": 2}))]
)
def test_create_cluster_dask_hpcconfig(monkeypatch, scale, expected):
    log = {}

    class FakeClient:
        def wait_for_workers(self, n, timeout=None):
            log["waited"] = (n, timeout)

        def close(self):
            pytest.fail("the returned client must stay open")

    class FakeCluster:
        def scale(self, *args, **kwargs):
            log["scale"] = (args, kwargs)

        def get_client(self):
            return FakeClient()

        def close(self):
            pytest.fail("the returned cluster must stay open")

    def cluster(name, **kwargs):
        log["cluster"] = (name, kwargs)
        return FakeCluster()

    monkeypatch.setitem(
        sys.modules, "dask_hpcconfig", types.SimpleNamespace(cluster=cluster)
    )

    client = helpers.create_cluster(
        "dask-hpcconfig:my-config", scale=scale, additional_kwargs={"x": 1}
    )

    assert isinstance(client, FakeClient)
    assert log == {
        "cluster": ("my-config", {"x": 1}),
        "scale": expected,
        "waited": (1, 300),
    }


def test_create_cluster_times_out_and_closes_owned_resources(monkeypatch):
    import distributed

    closed = []

    class FakeClient:
        def wait_for_workers(self, n, timeout=None):
            assert n == 1
            assert timeout == 300
            raise TimeoutError("no worker started")

        def close(self):
            closed.append("client")

    class FakeCluster:
        def get_client(self):
            return FakeClient()

        def close(self):
            closed.append("cluster")

    monkeypatch.setattr(distributed, "LocalCluster", FakeCluster)
    with pytest.raises(TimeoutError, match="no worker started"):
        helpers.create_cluster("local")
    assert closed == ["client", "cluster"]


def test_create_cluster_rejects_a_scheduler_address_with_a_path(monkeypatch):
    import distributed

    def unexpected_connection(*args, **kwargs):
        pytest.fail("invalid cluster spec attempted a scheduler connection")

    monkeypatch.setattr(distributed, "Client", unexpected_connection)
    with pytest.raises(ValueError, match="invalid cluster spec"):
        helpers.create_cluster("tcp://127.0.0.1:8786/path")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": 0},
        {"scale": {"n": 0}},
        {"scale": {"jobs": 0}},
        {"additional_kwargs": {"n_workers": 0}},
    ],
)
def test_create_cluster_rejects_a_local_cluster_without_workers(monkeypatch, kwargs):
    import distributed

    def unexpected_cluster(*args, **kwargs):
        pytest.fail("a cluster without workers must be rejected before starting it")

    monkeypatch.setattr(distributed, "LocalCluster", unexpected_cluster)
    with pytest.raises(ValueError, match="at least one worker"):
        helpers.create_cluster("local", **kwargs)


def _can_bind_a_port():
    import socket

    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
    except OSError:
        return False
    return True


@pytest.mark.skipif(not _can_bind_a_port(), reason="this environment allows no port")
def test_create_cluster_local():
    client = helpers.create_cluster(
        "local",
        # in-process communication: no port, no dashboard
        additional_kwargs={
            "processes": False,
            "n_workers": 1,
            "protocol": "inproc://",
            "dashboard_address": None,
        },
    )
    try:
        assert len(client.scheduler_info()["workers"]) == 1
    finally:
        cluster = client.cluster
        client.close()
        cluster.close()
