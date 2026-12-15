import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

GOOD_KEY = "sk-test-SECRETVALUE-123456"


class AuthenticationError(Exception):
    """Named like the SDK exception so the gateway's name-based mapping is exercised."""


class NetworkError(Exception):
    pass


class NotFoundError(Exception):
    pass


def _ds(identifier, task_type, categories, count=3, linking=True):
    return SimpleNamespace(
        full_name=identifier, name=identifier.split("/")[-1], task_type=task_type, samples_count=count, description=None,
        enable_object_linking=linking, enable_interpolation=None, enable_label_status_verified=False,
        task_attributes={"format_version": "0.1", "categories": categories})


class FakeSegments:
    """Stands in for the segments-ai SDK. Read-only methods only; any write attempt fails the test."""

    def __init__(self):
        self.keys_seen = []
        self.fail_with = None
        self.construct_error = None
        cats = [{"id": 1, "name": "lane_line"}, {"id": 2, "name": "Curb"}, {"id": 3, "name": "mystery"}]
        self.datasets = {"acme/tiles": _ds("acme/tiles", "pointcloud-vector", cats),
                         "acme/lights": _ds("acme/lights", "pointcloud-cuboid", [{"id": 1, "name": "traffic_light"}])}
        self.sample_attributes = None       # set by tests: attributes returned by get_sample(include_signed_url=True)
        self.get_sample_calls = []
        self.samples = [SimpleNamespace(name=f"tile_{i:04d}", uuid=f"u{i}", metadata={"batch": 77} if i % 2 else {},
                                        attributes={"pcd": {"url": "https://signed.example/secret.pcd"}},
                                        label=SimpleNamespace(label_status="LABELED") if i < 3 else None)
                        for i in range(5)]

    def factory(self, api_key):
        self.keys_seen.append(api_key)
        if self.construct_error:
            raise self.construct_error
        if api_key != GOOD_KEY:
            raise AuthenticationError("bad key")
        return self

    def _maybe_fail(self):
        if self.fail_with:
            raise self.fail_with

    def get_user(self):
        self._maybe_fail()
        return SimpleNamespace(username="tester")

    def get_datasets(self):
        self._maybe_fail()
        return list(self.datasets.values())

    def get_dataset(self, identifier):
        self._maybe_fail()
        if identifier not in self.datasets:
            raise NotFoundError("missing")
        return self.datasets[identifier]

    def get_sample(self, uuid, labelset=None, include_signed_url=False):
        self._maybe_fail()
        self.get_sample_calls.append((uuid, include_signed_url))
        if self.sample_attributes is None:
            raise NotFoundError("no such sample")
        return SimpleNamespace(uuid=uuid, name="s", attributes=self.sample_attributes, metadata={})

    def get_labelsets(self, identifier):
        return [SimpleNamespace(name="ground-truth", is_groundtruth=True)]

    def get_samples(self, identifier, labelset=None, per_page=500, page=1, **_):
        self._maybe_fail()
        return self.samples if page == 1 else []

    def __getattr__(self, name):
        if name.startswith(("add_", "update_", "delete_", "clone_", "upload_")):
            raise AssertionError(f"Write method {name} must not be called in Phase 2")
        raise AttributeError(name)


@pytest.fixture
def env(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", frontend_dist=tmp_path / "nodist", secret_key="test-passphrase",
                        login_max_failures=3, max_upload_mb=1)
    app = create_app(settings)
    fake = FakeSegments()
    app.state.segments_client_factory = fake.factory
    with TestClient(app) as client:
        yield SimpleNamespace(app=app, client=client, fake=fake, settings=settings)


def make_admin(env, username="admin", password="correct-horse-battery"):
    r = env.client.post("/api/auth/setup", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"X-CSRF-Token": r.json()["csrf_token"]}


def login_as(env, username, password):
    from fastapi.testclient import TestClient
    c = TestClient(env.app)
    r = c.post("/api/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return c, {"X-CSRF-Token": r.json()["csrf_token"]}


def add_user(env, h, username, role, password="another-long-password"):
    r = env.client.post("/api/auth/users", json={"username": username, "password": password, "role": role}, headers=h)
    assert r.status_code == 200, r.text
    return login_as(env, username, password)


def wait_job(client, job_id, timeout=10.0, until=("succeeded", "failed", "cancelled", "interrupted")):
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in until:
            return j
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {client.get(f'/api/jobs/{job_id}').json()}")
