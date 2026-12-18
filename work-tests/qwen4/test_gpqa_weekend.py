"""Exercise orchestration without starting a model or reserving TYD devices."""

from contextlib import contextmanager
from types import SimpleNamespace

import gpqa_weekend as weekend
import pytest


def test_service_config_and_assignments(tmp_path, monkeypatch):
    monkeypatch.setattr(weekend, "JOB", tmp_path)
    for i in (0, 1):
        args = weekend.parse(weekend.profile(i, "check"))
        _, env = weekend.prepare(args, {})
        assert env["Q_SERVE_LENGTH"] == env["QWEN4_SPARSE_GRAPH_MAX"] == "65536"
        assert env["Q_NATIVE_CHAT"] == env["Q_ASYNC"] == "1"
        assert env["Q_MTP"] == "3" and "Q_PREFIX" not in env
        assert env["DLC_VISIBLE_DEVICES"] == weekend.CARDS[i]
        cmd = weekend.client_command(i)
        assert cmd[cmd.index("--shard") + 1] == str(i)
        assert cmd[cmd.index("--shards") + 1] == "2"
        assert cmd[cmd.index("--url") + 1] == f"http://127.0.0.1:{args.port}"
        assert cmd[cmd.index("--output") + 1] in weekend.client_command(None)


@pytest.mark.parametrize("fail", [True, False])
def test_sequencing_and_cleanup(tmp_path, monkeypatch, fail):
    monkeypatch.setattr(weekend, "JOB", tmp_path)
    steps = []
    log = tmp_path / "log"
    log.write_text("all workers exited gracefully")

    def start(i, name, stack):
        steps.append(f"start{i}")
        stack.callback(steps.append, f"close{i}")
        return SimpleNamespace(poll=lambda: None, returncode=0), log

    @contextmanager
    def client(cmd, dest):
        i = cmd[cmd.index("--shard") + 1]
        steps.append(f"client{i}")
        yield SimpleNamespace(poll=lambda: int(fail))

    monkeypatch.setattr(weekend, "start_server", start)
    monkeypatch.setattr(weekend, "owned", client)
    monkeypatch.setattr(weekend, "count", lambda i: 99)
    if fail:
        with pytest.raises(RuntimeError, match="incomplete"):
            weekend.supervise([0, 1])
    else:
        weekend.supervise([0, 1])
    assert steps[:4] == ["start0", "start1", "client0", "client1"]
    assert sorted(steps[4:]) == ["close0", "close1"]


def test_stop_and_fault_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(weekend, "JOB", tmp_path)
    log = tmp_path / "log"
    server = SimpleNamespace(poll=lambda: None)
    log.write_text("DLC_ASSERT")
    with pytest.raises(RuntimeError, match="service fault"):
        weekend.check_service(server, log)
    (tmp_path / "STOP").touch()
    with pytest.raises(KeyboardInterrupt):
        weekend.check_service(server, log)
