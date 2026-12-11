"""The queue's coordinator over a directory store and a fake cloud: when a VM starts, when it is deleted, lost jobs,
the spend cap, the summary."""
import time

from lab.queue import coordinator as C
from lab.queue import jobs as J
from lab.records.remote import DirRemote
from tests.test_lab_queue import sub, tree

CFG = C.Config(cap_usd=10.0, usd_per_hour=3.6, batch=2, max_wait_s=600.0)       # 0.1 cents a second


class FakeCloud:
    def __init__(self):
        self.vms, self.calls, self.fail = {}, [], set()

    def state(self, name):
        return self.vms.get(name)

    def start(self, name, only):
        self.calls.append(("start", name, only))
        if name in self.fail:
            self.vms[name] = "idle"                 # created, its runner never came up
            raise RuntimeError("setup failed")
        self.vms[name] = "busy"

    def drain(self, name):
        self.calls.append(("drain", name))

    def delete(self, name):
        self.calls.append(("delete", name))
        del self.vms[name]


def make(tmp_path):
    remote, cloud, now = DirRemote(tmp_path / "store"), FakeCloud(), [time.time()]
    c = C.Coordinator(remote, cloud, CFG, clock=lambda: now[0])

    def tick(advance=0.0):
        now[0] += advance
        acts = c.tick()
        for t in c.starting.values():
            t.join()
        return acts
    tick.now = now
    return remote, cloud, c, tick


def claim(remote, job, vm, n=1):
    J.put_json(remote, f"{J.JOBS}/{job.id}/claim-{n}.json", {"vm": vm})


def test_the_shared_vm_waits_for_a_batch_or_a_long_wait_and_an_urgent_job_starts_its_own(tmp_path):
    remote, cloud, c, tick = make(tmp_path)
    t = tree(tmp_path)
    a = sub(remote, t)
    assert tick() == [] and tick(599) == []                         # one job, not waited long enough
    assert tick(2) == [("start", "lab-queue", None)]                # the oldest has waited 10 minutes
    assert tick() == [] and cloud.calls == [("start", "lab-queue", None)]      # up: nothing more to start
    u = sub(remote, t, urgent=True)
    own = f"lab-q-{u.id[-6:]}"
    assert tick() == [("start", own, u.id)]
    claim(remote, a, "lab-queue"), claim(remote, u, own)
    J.end(remote, a.id, "done", at=tick.now[0]), J.end(remote, u.id, "done", at=tick.now[0])
    cloud.vms.update({"lab-queue": "idle", own: "idle"})            # both runners exited
    assert set(tick(100)) == {("delete", "lab-queue"), ("delete", own)} and cloud.vms == {}
    usage = [c.q._json(k) for k in remote.keys(C.USAGE)]
    assert len(usage) == 2 and abs(sum(x["usd"] for x in usage) - (100 + 100) * 0.001) < 1e-6
    sub(remote, t), sub(remote, t)
    assert tick() == [("start", "lab-queue", None)]                 # a batch of two starts it at once


def test_a_job_whose_vm_went_away_runs_once_more_then_fails_and_its_dependents_with_it(tmp_path):
    remote, cloud, c, tick = make(tmp_path)
    t = tree(tmp_path)
    a = sub(remote, t)
    b = sub(remote, t, after=(a.id,))
    x = sub(remote, t)
    J.cancel(remote, x.id)
    assert ("end", x.id, "cancelled", "cancelled") in tick()        # a cancelled waiting job never starts
    assert tick(601) == [("start", "lab-queue", None)]
    claim(remote, a, "lab-queue")
    cloud.vms["lab-queue"] = "gone"                                 # preempted under the job
    assert sorted(tick()) == [("delete", "lab-queue"), ("lost", a.id, 1)]
    assert tick() == [("start", "lab-queue", None)]                 # waiting again, long enough: a fresh VM
    claim(remote, a, "lab-queue", 2)
    cloud.vms["lab-queue"] = "idle"                                 # its runner died with the job claimed
    assert sorted(tick()) == [("delete", "lab-queue"), ("lost", a.id, 2)]
    assert tick() == [("end", a.id, "failed", "failed: its VM went away 2 times")]
    assert tick() == [("end", b.id, "failed", f"failed: {a.id} did not finish")]
    assert tick() == [] and [s.state for s in c.q.statuses()].count("failed") == 2


def test_past_the_cap_nothing_starts_and_running_vms_drain_and_a_failed_start_waits(tmp_path):
    remote, cloud, c, tick = make(tmp_path)
    t = tree(tmp_path)
    cloud.fail.add("lab-queue")
    sub(remote, t), sub(remote, t)
    assert tick() == [("start", "lab-queue", None)]
    assert tick() == [("delete", "lab-queue")]                      # the failed VM is not left up
    assert tick(C.RETRY_S - 5) == [] and len(cloud.calls) == 2      # it ran nothing: no new try yet
    assert tick(10) == [("start", "lab-queue", None)] and tick() == [("delete", "lab-queue")]
    assert tick(C.RETRY_S + 1) == [("start", "lab-queue", None)] and tick() == [("delete", "lab-queue")]
    assert tick(C.RETRY_S + 1) == [] and c.fails == {"lab-queue": 3}       # three in a row: not started again
    cloud.fail.clear()
    c.fails.clear()
    assert tick() == [("start", "lab-queue", None)]
    assert c.spent() < 0.01 and tick(9000) == []                    # $9.00 of VM time: under the cap
    u = sub(remote, t, urgent=True)
    assert tick(1100) == [("drain", "lab-queue")]                   # $10.10: nothing starts, the VM finishes its job
    assert all(call[0] != "start" or call[1] == "lab-queue" for call in cloud.calls) and u.id


def test_a_restarted_coordinator_adopts_the_vm_it_finds_and_the_summary_counts_the_night(tmp_path):
    remote, cloud, c, tick = make(tmp_path)
    t = tree(tmp_path)
    a = sub(remote, t, owner="night")
    cloud.vms["lab-queue"] = "idle"
    assert tick() == [("delete", "lab-queue")]                      # left up by a coordinator before this one
    claim(remote, a, "v")
    J.end(remote, a.id, "killed", "stalled", seconds=42.0)
    text = C.summary(remote, 12)
    assert text.startswith("last 12 h: 1 killed; $0.00 of GPU over 0.0 VM-hours")
    assert a.id in text and "[stalled]" in text and "night" in text
    assert C.summary(remote, 12, now=time.time() + 13 * 3600).startswith("last 12 h: no jobs ended; $0.00")
