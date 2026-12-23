"""Validate metrics extraction and fail closed on mismatched timing inputs."""

import json

import pytest
from benchmark import check_output, spec_totals
from performance_comparison import acceptance


def test_metrics_counter_labels_and_deltas(tmp_path):
    counters = {"drafts": 2, "draft_tokens": 6, "accepted_tokens": 4}
    lines = [
        f'vllm:spec_decode_num_{key}_total{{engine="{engine}"}} {value}.0'
        for engine in range(2)
        for key, value in counters.items()
    ]
    actual = spec_totals(
        "\n".join(["# TYPE vllm:spec_decode_num_drafts_total counter", *lines])
    )
    assert actual == {k: 2 * v for k, v in counters.items()}
    with pytest.raises(RuntimeError):
        spec_totals(lines[0])
    file = tmp_path / "acceptance-http.jsonl"
    data = dict(input=128, concurrency=4, before=counters, after=actual, **counters)
    file.write_text(json.dumps(data))
    assert acceptance(tmp_path, 3) == {(128, 4): counters}
    file.write_text(json.dumps({**data, "accepted_tokens": 7}))
    with pytest.raises(ValueError):
        acceptance(tmp_path, 3)
    file.write_text(json.dumps(data) + "\n" + json.dumps(data))
    with pytest.raises(ValueError):
        acceptance(tmp_path, 3)


def test_sse_guard_across_event_boundaries(tmp_path):
    check_output(tmp_path, 128, [1, 2], ["using !", " ok"])
    for mark in ("!", "！"):
        with pytest.raises(RuntimeError):
            check_output(tmp_path, 128, [0] * 5, [mark * 2, mark * 3])
    assert len((tmp_path / "abnormal.jsonl").read_text().splitlines()) == 2


def test_graph_replay_evidence_requires_requested_batch():
    from performance_comparison import full_batch_evidence, replay_evidence

    log = """Qwen4 graph replay 4 1 live 1
    Qwen4 graph replay 4 100 live 1
    Qwen4 graph replay 8 1 live 2
    Qwen4 proposer replay 13 4 3 9 mixed
    Qwen4 sparse graph replay 16 10 live 4
    Capturing CUDA graphs 16"""
    seen = replay_evidence(log, 3)
    assert seen == {
        "dense": {1: 100, 2: 1},
        "sparse": {4: 10},
        "proposer": {4: 9},
        "sparse_draft": {},
    }
    assert full_batch_evidence(seen, 128, 1)
    assert not full_batch_evidence(seen, 128, 4)
    assert full_batch_evidence(seen, 3968, 4)
    assert not full_batch_evidence(seen, 2048, 2)
    with pytest.raises(ValueError, match="verification"):
        replay_evidence("Qwen4 graph replay 4 1 live 4", 3)
    with pytest.raises(ValueError, match="proposal"):
        replay_evidence("Qwen4 proposer replay 17 4 3 1", 3)


def test_profile_switches_are_isolated():
    from profile_run import parse, prepare

    contaminated = {
        "QWEN4_FIXED_MOE": "1",
        "Q_NATIVE_PERF": "/old",
        "Q_MTP": "3",
        "DLC_SYN_GRAPH_CACHE": "1",
        "VLLM_USE_DLC_COL_MAJOR_MATMUL": "1",
        "QWEN4_LOCAL_ARGMAX": "1",
        "LD_LIBRARY_PATH": "/old",
        "Q_ASYNC": "1",
        "QWEN4_GRAPH_STATS": "1",
        "Q_M5_ALIGNMENT": "legacy",
    }

    def profile(name, case="bench", *extra):
        return prepare(
            parse(["test-a", name, case, "--wheel", "/tmp/w", *extra]), contaminated
        )

    cmd, recovery = profile("eager", "smoke")
    assert "--prefix" not in cmd
    assert not set(contaminated).intersection(recovery) - {"LD_LIBRARY_PATH"}
    assert "/old" not in recovery["LD_LIBRARY_PATH"]
    _, target = profile("target")
    assert target["Q_GRAPH"] == "1" and "Q_NATIVE_PERF" not in target
    assert target["QWEN4_GRAPH_STATS"] == "0" and "Q_MTP" not in target
    _, fast = profile("fast")
    assert "Q_NATIVE_PERF" in fast and "Q_MTP" not in fast
    cmd, mtp = profile("mtp3", "prefix", "--async-scheduling")
    assert "--prefix" in cmd and mtp["Q_PREFIX_SUITE"] == mtp["Q_ASYNC"] == "1"
    assert mtp["Q_MTP"] == "3" and "QWEN4_LOCAL_ARGMAX" not in mtp
    for extra in (("--devices", "0,0,1,2"), ("--concurrency", "4", "4"), ("--prefix",)):
        with pytest.raises(SystemExit):
            profile("mtp3", "bench", *extra)


@pytest.mark.parametrize(
    "timeout,active,done,expected",
    [
        (20, 0, False, ["cancel", "stop"]),
        (0, 0, False, ["stop"]),
        (20, 1, False, ["stop"]),
        (20, 0, True, ["stop"]),
        (None, 0, False, ["stop"]),
    ],
)
def test_shutdown_drains_active_requests(timeout, active, done, expected):
    from types import SimpleNamespace

    from serve_drained import before_shutdown

    calls = []
    client = SimpleNamespace(
        output_handler=SimpleNamespace(done=lambda: done),
        get_num_unfinished_requests=lambda: active,
    )
    shutdown = before_shutdown(
        lambda obj, timeout: calls.append("stop"), lambda task: calls.append("cancel")
    )
    shutdown(client, timeout=timeout)
    assert calls == expected


def test_sparse_and_dense_evidence_are_depth_and_shape_specific():
    from performance_comparison import (
        full_batch_evidence,
        proposal_evidence,
        replay_evidence,
        target_programs,
    )

    assert target_programs(1924, 0) == ["dense"]
    assert target_programs(1925, 0) == ["dense", "sparse"]
    assert target_programs(2048, 0) == ["dense", "sparse"]
    assert target_programs(2048, 3) == ["sparse"]
    assert target_programs(2051, 0) == ["sparse"]
    seen = replay_evidence("Qwen4 sparse graph replay 4 100 live 4", 0)
    assert not full_batch_evidence(seen, 2048, 4, 0)
    assert full_batch_evidence(seen, 3968, 4, 0)
    assert proposal_evidence(seen, 3968, 4, 0) is None
    log = """Qwen4 sparse draft replay 0 16 4 10
    Qwen4 sparse draft replay 1 4 4 11
    Qwen4 sparse draft replay 2 1 1 12"""
    assert not proposal_evidence(replay_evidence(log, 3), 3968, 4, 3)
    log += "\nQwen4 sparse draft replay 2 4 4 10"
    assert proposal_evidence(replay_evidence(log, 3), 3968, 4, 3)
    assert not proposal_evidence(replay_evidence(log, 3), 1984, 4, 3)
    with pytest.raises(ValueError, match="sparse draft"):
        replay_evidence("Qwen4 sparse draft replay 1 16 4 1", 3)


def test_foreground_services_and_sparse_profile_switches():
    from profile_run import parse, prepare

    def run(case, *extra):
        return prepare(
            parse(["test-front", "mtp3", case, "--wheel", "/tmp/w", *extra]), {}
        )

    _, serve = run("serve", "--prefix", "--async-scheduling", "--resume-prompt")
    assert serve["Q_SERVE"] == serve["Q_PREFIX"] == serve["Q_ASYNC"] == "1"
    cmd, extended = run(
        "serve",
        "--tile-gather",
        "--sparse-capacity",
        "32768",
        "--async-scheduling",
        "--reuse-sparse-keys",
    )
    assert extended["Q_SERVE_LENGTH"] == extended["QWEN4_SPARSE_GRAPH_MAX"] == "32768"
    assert cmd[cmd.index("--length") + 1] == "32768"
    assert extended["QWEN4_RESUME_PROMPT"] == extended["QWEN4_REUSE_SPARSE_KEYS"] == "1"
    with pytest.raises(SystemExit):
        run("media-serve", "--tile-gather", "--sparse-capacity", "32768")
    assert not {"Q_HTTP_FEATURES", "Q_BENCH", "Q_TOOL_WORKFLOW"}.intersection(serve)
    _, media = run("media-serve", "--prefix")
    assert media["Q_MEDIA_HTTP"] == "serve" and "Q_API" not in media
    assert media["Q_HBM"] == serve["Q_HBM"] == "0"
    _, long = run(
        "long", "--sparse-capacity", "32768", "--tile-gather", "--long-cases", "4"
    )
    assert long["QWEN4_SPARSE_GRAPH_MAX"] == "32768" and long["Q_LONG_N"] == "4"
    _, draft = run("draft", "--tile-gather", "--batched-qsa", "--compact-sparse-draft")
    assert draft["QWEN4_COMPACT_SPARSE_DRAFT"] == "1"
    with pytest.raises(SystemExit):
        run("draft", "--compact-sparse-draft")
    with pytest.raises(SystemExit):
        run("long", "--sparse-capacity", "32768")


def test_probe_requires_its_original_scripts_and_separate_manifest(tmp_path):
    from archive import digest
    from performance_archive import collect

    probe = tmp_path / "runs" / "probe-1"
    probe.mkdir(parents=True)
    for name in ("smi", "log", "probe.py"):
        (probe / name).write_text(name)
    (probe / "code.sha256").write_text(digest(probe / "probe.py") + "  probe.py\n")
    files, entries = collect(tmp_path, [], [probe.name])
    assert probe / "probe.py" in files and entries[probe.name]["devices"] is None
    with pytest.raises(ValueError, match="duplicate"):
        collect(tmp_path, [], [probe.name, probe.name])
    (probe / "probe.py").write_text("changed")
    with pytest.raises(ValueError, match="invalid artifact"):
        collect(tmp_path, [], [probe.name])
    (probe / "env").write_text("settings")
    with pytest.raises(ValueError, match="full run manifest"):
        collect(tmp_path, [], [probe.name])


def test_tp8_runs_do_not_inherit_tp4_optimizations():
    from profile_run import parse, prepare

    def select(profile, case, *extra):
        return parse(
            [
                "eight",
                profile,
                case,
                "--devices",
                "0,1,2,3,4,5,6,7",
                "--wheel",
                "/tmp/w",
                *extra,
            ]
        )

    for profile in ("eager", "target"):
        _, env = prepare(select(profile, "draft"), {"Q_NATIVE_PERF": "/tmp/old"})
        assert env["Q_VERIFY_RUNTIME"] == env["Q_DRAFT"] == "1"
        assert env["DLC_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
        assert "Q_NATIVE_PERF" not in env and "Q_MTP" not in env
        assert ("Q_GRAPH" in env) == (profile == "target")
    for args in (
        ("mtp3", "draft"),
        ("fast", "draft"),
        ("target", "serve"),
        ("target", "draft", "--async-scheduling"),
        ("eager", "draft", "--prefix"),
    ):
        with pytest.raises(SystemExit):
            select(*args)


def test_continuation_runs_without_prefix_reuse():
    from profile_run import parse, prepare

    args = [
        "fill",
        "mtp3",
        "continuation",
        "--wheel",
        "/tmp/w",
        "--async-scheduling",
        "--tile-gather",
        "--sparse-capacity",
        "32768",
    ]
    cmd, env = prepare(parse(args), {"Q_PREFIX": "1"})
    assert env["Q_LONG_CONTINUATION"] == env["Q_LONG"] == env["Q_VERIFY_RUNTIME"] == "1"
    assert env["QWEN4_SPARSE_GRAPH_MAX"] == cmd[cmd.index("--length") + 1] == "32768"
    assert "Q_PREFIX" not in env and "--prefix" not in cmd
    with pytest.raises(SystemExit):
        parse([*args, "--prefix"])


def test_verified_wheel_replay_rejects_modified_or_extra_modules(tmp_path):
    import hashlib
    from zipfile import ZipFile

    from verify_wheel import verify

    root = tmp_path / ("a" * 40)
    root.mkdir()
    (root / "tree").write_text(root.name)
    for name in ("source.patch", "base", "engine", "build-env.txt"):
        (root / name).write_text(name)
    with ZipFile(root / "sample.whl", "w") as z:
        z.writestr("vllm_cl/__init__.py", "# original")
    manifest = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.name}\n"
        for p in root.iterdir()
    )
    (root / "SHA256SUMS").write_text(manifest)
    assert verify(root, unpack=True) == (root.name, 1)
    with pytest.raises(FileExistsError):
        verify(root, unpack=True)
    extra = root / "unpacked/vllm_cl/extra.py"
    extra.write_text("# extra")
    with pytest.raises(ValueError, match="files differ"):
        verify(root)
    extra.unlink()
    (root / "unpacked/vllm_cl/__init__.py").write_text("# modified")
    with pytest.raises(ValueError, match="modified unpacked file"):
        verify(root)
    (root / "SHA256SUMS").write_text("")
    with pytest.raises(ValueError, match="incomplete manifest"):
        verify(root)


def test_cold_report_distinguishes_speculation_from_physical_limit(tmp_path):
    from long_graph_report import continuation_report

    (tmp_path / "effective.json").write_text(
        json.dumps(
            {
                "prefix": False,
                "async_effective": True,
                "async_requested": True,
                "mtp_depth": 3,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "enforce_eager": False,
            }
        )
    )
    (tmp_path / "env").write_text(
        "Q_LONG_CONTINUATION=1\nQWEN4_GRAPH_STATS=1\nQWEN4_SPARSE_GRAPH_MAX=32768\n"
    )
    rows, replays = [], []
    memory = ["perf_s,tyd0_used_mb,tyd1_used_mb"]
    for i, n in enumerate((4096, 8192, 16384, 32768)):
        (tmp_path / f"continuation-{n}.json").write_text(json.dumps([42] * (n - 128)))
        rows.append(
            {
                "n": n,
                "input": n - 128,
                "output": [42] * 128,
                "dt": 1,
                "start": i,
                "end": i + 1,
                "key": "172903",
                "text": "172903\nReport",
                "cached": 0,
                "stop": "length",
            }
        )
        memory.append(f"{i + 0.5},200,{1000 + i}")
        replays.append(
            f"Qwen4 sparse graph replay 4 {i + 1} live 1 end {min(n + 4, 32768)}"
        )
    (tmp_path / "hbm-samples.csv").write_text("\n".join(memory))
    records = tmp_path / "continuation.jsonl"
    records.write_text("\n".join(map(json.dumps, rows)))
    log = tmp_path / "log"
    normal = "\n".join([*replays, "all workers exited gracefully"])
    log.write_text(normal)
    result = continuation_report(tmp_path)["results"]
    assert [v["peak_mb"] for v in result] == [1000, 1001, 1002, 1003]
    assert result[0]["output"] == 128 and result[0]["last_graph_end"] == 4100
    log.write_text(normal.replace("end 32768", "end 32769"))
    with pytest.raises(ValueError, match="graph end"):
        continuation_report(tmp_path)
    log.write_text(normal)
    rows[1]["cached"] = 512
    records.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="8192"):
        continuation_report(tmp_path)


def test_mtp_isolation_rejects_other_algorithm_changes():
    from performance_comparison import mtp_switches

    base = {"Q_PORT": "10", "QWEN4_HC_INJECT_LIMIT": "256", "QWEN4_FIXED_MOE": "1"}
    switches = {"Q_MTP": "3", "QWEN4_PROPOSER_GRAPH": "1"}
    trial = {**base, **switches, "Q_PORT": "11"}
    assert mtp_switches(base, trial) == switches
    for key in (
        "QWEN4_HC_INJECT_LIMIT",
        "QWEN4_FIXED_MOE",
        "QWEN4_RESUME_PROMPT",
        "Q_ASYNC",
    ):
        with pytest.raises(ValueError, match="unrelated"):
            mtp_switches(base, {**trial, key: "0"})
    with pytest.raises(ValueError, match="baseline"):
        mtp_switches(trial, trial)


def test_mixed_api_bursts_are_explicit_and_do_not_leak_to_bench():
    from profile_run import parse, prepare

    def profile(case, *options):
        args = parse(["mixed", "mtp3", case, "--wheel", "/tmp/w", *options])
        return prepare(args, {"Q_API_BATCHES": "1000"})[1]

    assert "Q_API_BATCHES" not in profile("bench")
    assert "Q_API_BATCHES" not in profile("api")
    assert profile("api", "--api-batches", "100")["Q_API_BATCHES"] == "100"
    for case, number in (("bench", "10"), ("api", "0"), ("serve", "100")):
        with pytest.raises(SystemExit):
            profile(case, "--api-batches", number)


def test_64k_uses_matching_graph_and_server_budgets():
    from profile_run import parse, prepare

    options = ["--wheel", "/tmp/w", "--tile-gather", "--sparse-capacity", "65536"]
    args = parse(["long-context", "mtp3", "serve", *options])
    command, env = prepare(args, {})
    assert env["QWEN4_SPARSE_GRAPH_MAX"] == env["Q_SERVE_LENGTH"] == "65536"
    assert command[command.index("--length") + 1] == "65536"
    for case in ("long", "continuation", "media-serve"):
        with pytest.raises(SystemExit):
            parse(["bad", "mtp3", case, *options])


@pytest.mark.parametrize(
    "changes, expected",
    [
        ((0.001, 0, 0), True),
        ((0, -0.001, 0), True),
        ((0, 0, -0.001), True),
        ((3.39, -0.61, -3.65), True),
        ((0, 0, 0), False),
        ((-0.1, 0, 0.2), False),
        ((0.05, 0.1, -0.2), None),
        ((9.81, 6.3, -16.2), None),
    ],
)
def test_timing_changes_capture_small_wins_and_tradeoffs(changes, expected):
    from service_comparison import timing_changes

    result = timing_changes(*changes)
    assert result["passes_timing"] is expected
    if expected is None:
        assert result["improved_metrics"] and result["regressed_metrics"]
