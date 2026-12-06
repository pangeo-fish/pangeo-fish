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
        def wait_for_workers(self, n):
            log["waited"] = n

    class FakeCluster:
        def scale(self, *args, **kwargs):
            log["scale"] = (args, kwargs)

        def get_client(self):
            return FakeClient()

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
        "waited": 1,
    }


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
