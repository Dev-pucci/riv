import time

from app.models import Job

from .conftest import add_user, make_admin, wait_job


def test_selftest_runs_with_progress(env):
    h = make_admin(env)
    jid = env.client.post("/api/jobs/selftest", json={"steps": 3, "delay": 0.05}, headers=h).json()["id"]
    j = wait_job(env.client, jid)
    assert j["status"] == "succeeded" and j["progress"] == 1.0 and j["result"] == {"steps": 3}
    assert any(x["id"] == jid for x in env.client.get("/api/jobs").json())


def test_cancel_running_job(env):
    h = make_admin(env)
    jid = env.client.post("/api/jobs/selftest", json={"steps": 40, "delay": 0.1}, headers=h).json()["id"]
    wait_job(env.client, jid, until=("running",))
    assert env.client.post(f"/api/jobs/{jid}/cancel", headers=h).status_code == 200
    assert wait_job(env.client, jid)["status"] == "cancelled"
    assert env.client.post(f"/api/jobs/{jid}/cancel", headers=h).status_code == 409   # already finished


def test_failed_job_records_error(env):
    h = make_admin(env)
    def boom(ctx):
        raise RuntimeError("deliberate failure")
    env.app.state.jobs.register("test.boom", boom)
    jid = env.app.state.jobs.submit("test.boom", {}, "admin")
    j = wait_job(env.client, jid)
    assert j["status"] == "failed" and "deliberate failure" in j["error"]


def test_restart_marks_running_jobs_interrupted(env):
    make_admin(env)
    with env.app.state.session_factory() as db:
        db.add(Job(id="stuck-1", type="system.selftest", status="running", params={}))
        db.add(Job(id="done-1", type="system.selftest", status="succeeded", params={}))
        db.commit()
    assert env.app.state.jobs.recover() == 1
    assert env.client.get("/api/jobs/stuck-1").json()["status"] == "interrupted"
    assert env.client.get("/api/jobs/done-1").json()["status"] == "succeeded"


def test_job_system_does_not_block_requests(env):
    h = make_admin(env)
    env.client.post("/api/jobs/selftest", json={"steps": 10, "delay": 0.2}, headers=h)
    start = time.time()
    assert env.client.get("/api/system/status").status_code == 200
    assert time.time() - start < 1.0


def test_viewer_cannot_run_or_cancel(env):
    h = make_admin(env)
    v, vh = add_user(env, h, "viewer1", "viewer")
    assert v.post("/api/jobs/selftest", json={}, headers=vh).status_code == 403
    assert v.get("/api/jobs").status_code == 200
