"""The benchmark table tool: reading reports, labels, rows, ratios, errors, missing files and the outputs.

Every report here is a small fake written to ``tmp_path``; nothing is measured.
"""

import json

import pytest

from tools.release_run import bench_table


def _environment(host):
    return {"utc": "2026-01-01T00:00:00+00:00", "host": host, "cpu_count": 8, "usable_cpus": 8,
            "load_average": [0.1, 0.2, 0.3], "processor": "x86_64", "python": "3.12.0", "platform": "Linux",
            "packages": {"neuron_sim": "0.1.0", "mujoco": "3.2.0", "numpy": "2.0.0", "nki": None}}


def _run(scene, nenv, rate, ignored=None, **diagnostics):
    """An engine run record; its diagnostics say the state stayed sound unless ``diagnostics`` say otherwise."""
    route = {"execution": "chip", "settings_ignored": ignored}
    record = {"scene": scene, "nenv": nenv, "device": "trainium", "env_steps_per_s": rate, "route": route,
              "flags_nonzero": 0, "flags_set": {}, "nonfinite_envs": 0}
    record.update(diagnostics)
    return record


def _cpu_run(scene, nenv, rate, nonfinite_envs=0):
    return {"scene": scene, "nenv": nenv, "device": "cpu", "env_steps_per_s": rate, "nonfinite_envs": nonfinite_envs}


def _check_record(scene, finite=True, **fields):
    record = {"scene": scene, "nenv": 4, "device": "trainium", "steps": 50, "finite": finite,
              "qpos_max_abs_error": 1e-4, "qvel_max_abs_error": 2e-3}
    record.update(fields)
    return record


def _write(path, report):
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


@pytest.fixture
def reports(tmp_path):
    """A baseline and two engine reports over two scenes, with an error run, a dropped setting and checks."""
    baseline = _write(tmp_path / "cpu.json", {
        "schema": 1, "kind": "mujoco_cpu", "environment": _environment("cpu-host"), "mujoco": "3.2.0",
        "threads": 8, "arguments": {"threads": 8, "chunk_steps": 50},
        "runs": [_cpu_run("arm", 1, 1000.0), _cpu_run("arm", 64, 40000.0)],
    })
    fused = _write(tmp_path / "fused.json", {
        "schema": 1, "kind": "neuron_sim", "environment": _environment("chip-host"),
        "arguments": {"device": "trainium", "fused": True, "substeps": 1, "cores": 8, "envs_per_partition": 1},
        "runs": [_run("arm", 64, 20000.0), _run("arm", 1024, 160000.0, "islands are on"),
                 _run("arm", 4096, 120000.0, "islands are on"),
                 {"scene": "boxstack", "nenv": 64, "error": "RuntimeError: device lost"}],
        "checks": [{"scene": "arm", "nenv": 4, "device": "trainium", "steps": 50, "finite": True,
                    "qpos_max_abs_error": 1e-4, "qvel_max_abs_error": 2e-3},
                   {"scene": "arm", "nenv": 4, "device": "trainium", "steps": 50, "finite": True,
                    "qpos_max_abs_error": 3e-4, "qvel_max_abs_error": 1e-3}],
    })
    default = _write(tmp_path / "default.json", {
        "schema": 1, "kind": "neuron_sim", "environment": _environment("chip-host"),
        "arguments": {"device": "trainium", "fused": False}, "runs": [_run("arm", 64, 10000.0)],
        "checks": [_check_record("arm")],
    })
    return {"baseline": baseline, "fused": fused, "default": default, "folder": tmp_path}


def test_label_of():
    assert bench_table.label_of("results/fused.json") == ("fused", "results/fused.json")
    assert bench_table.label_of("fast=results/fused.json") == ("fast", "results/fused.json")
    assert bench_table.label_of("dir=x/fused.json") == ("dir", "x/fused.json")
    # Text before '=' that looks like a path is not a label.
    assert bench_table.label_of("a/b=c.json") == ("b=c", "a/b=c.json")
    assert bench_table.label_of("=c.json") == ("=c", "=c.json")


def test_load_report_accepts_both_kinds(reports):
    assert bench_table.load_report(reports["baseline"])["kind"] == "mujoco_cpu"
    assert bench_table.load_report(reports["fused"])["kind"] == "neuron_sim"


@pytest.mark.parametrize("content, message", [
    ("not json", "not valid JSON"),
    ("[1, 2]", "not a JSON object"),
    ('{"schema": 2, "kind": "neuron_sim", "runs": []}', "schema 2"),
    ('{"schema": 1, "kind": "other", "runs": []}', "kind 'other'"),
    ('{"schema": 1, "kind": "neuron_sim", "runs": {}}', "'runs' is not a list"),
])
def test_load_report_rejects_bad_files(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        bench_table.load_report(path)


def test_load_report_missing_file(tmp_path):
    with pytest.raises(OSError):
        bench_table.load_report(tmp_path / "absent.json")


def test_collect_rows_and_ratios(reports):
    table = bench_table.collect([str(reports["fused"]), f"plain={reports['default']}"], str(reports["baseline"]))
    assert table["schema"] == 1 and table["kind"] == "bench_table"
    assert table["baseline"] == "MuJoCo CPU"
    assert [config["label"] for config in table["configs"]] == ["MuJoCo CPU", "fused", "plain"]
    assert table["configs"][0]["baseline"] is True and table["configs"][0]["device"] == "cpu"
    assert table["configs"][1]["settings"] == "fused, cores=8"
    assert table["configs"][2]["settings"] == ""
    assert list(table["scenes"]) == ["arm", "boxstack"]

    arm = table["scenes"]["arm"]
    assert arm["nenv"] == [1, 64, 1024, 4096]
    labels = [row["label"] for row in arm["rows"]]
    assert labels == ["MuJoCo CPU", "fused", "plain"]
    base, fused, plain = arm["rows"]
    assert base["rates"] == {"1": 1000.0, "64": 40000.0, "1024": None, "4096": None}
    assert base["best"] == 40000.0 and base["best_nenv"] == 64 and base["vs_baseline"] == pytest.approx(1.0)
    assert base["ratio_status"] == "baseline"
    assert fused["best"] == 160000.0 and fused["best_nenv"] == 1024
    assert (fused["eligible_best"], fused["eligible_nenv"]) == (160000.0, 1024)
    assert fused["vs_baseline"] == pytest.approx(4.0) and fused["ratio_status"] == "ok"
    assert plain["vs_baseline"] == pytest.approx(0.25)
    assert fused["ignored"] == ["islands are on"]
    assert fused["states"] == {"1": None, "64": "clean", "1024": "clean", "4096": "clean"}
    assert fused["check"] == {"nenv": 4, "steps": 50, "qpos_max_abs_error": pytest.approx(3e-4),
                              "qvel_max_abs_error": pytest.approx(2e-3), "finite": True, "status": "passed"}
    assert base["check"] is None and base["ignored"] == [] and base["errors"] == []

    boxstack = table["scenes"]["boxstack"]
    assert boxstack["nenv"] == [64]
    (row,) = boxstack["rows"]
    assert row["label"] == "fused" and row["rates"] == {"64": None} and row["best"] is None
    assert row["vs_baseline"] is None and row["ratio_status"] == "baseline has no eligible run"
    assert row["errors"] == [{"kind": "run", "nenv": 64, "error": "RuntimeError: device lost"}]

    assert set(table["environments"]) == {"MuJoCo CPU", "fused", "plain"}
    assert set(table["environments"]["fused"]) == {"utc", "host", "cpu_count", "load_average", "packages"}
    assert table["environments"]["MuJoCo CPU"]["host"] == "cpu-host"
    assert table["missing"] == []


def test_collect_without_baseline_has_no_ratio(reports):
    table = bench_table.collect([str(reports["fused"])])
    assert table["baseline"] is None
    assert all(row["vs_baseline"] is None and row["ratio_status"] == "no baseline"
               for scene in table["scenes"].values() for row in scene["rows"])
    assert "vs MuJoCo CPU" not in bench_table.render(table)


def test_collect_missing_and_bad_files(reports):
    folder = reports["folder"]
    bad = folder / "bad.json"
    bad.write_text("{", encoding="utf-8")
    table = bench_table.collect([str(folder / "absent.json"), str(bad), str(reports["fused"])],
                                str(folder / "no-cpu.json"))
    assert table["baseline"] is None
    assert [config["label"] for config in table["configs"]] == ["fused"]
    missing = {item["label"]: item for item in table["missing"]}
    assert set(missing) == {"MuJoCo CPU", "absent", "bad"}
    assert missing["absent"]["reason"] == "file not found"
    assert "not valid JSON" in missing["bad"]["reason"]


def test_baseline_must_be_a_cpu_report(reports):
    table = bench_table.collect([], str(reports["fused"]))
    assert table["baseline"] is None and table["configs"] == []
    assert "mujoco_cpu" in table["missing"][0]["reason"]


def test_duplicate_labels_are_numbered(reports):
    table = bench_table.collect([str(reports["fused"]), str(reports["fused"]), f"fused={reports['default']}"])
    assert [config["label"] for config in table["configs"]] == ["fused", "fused (2)", "fused (3)"]


def test_check_with_nonfinite_error_and_check_failure(tmp_path):
    path = _write(tmp_path / "r.json", {
        "schema": 1, "kind": "neuron_sim", "arguments": {"device": "simulator"},
        "runs": [_run("arm", 8, 5.5)],
        "checks": [{"scene": "arm", "nenv": 4, "steps": 10, "finite": False, "qpos_max_abs_error": None,
                    "qvel_max_abs_error": 1.0},
                   {"scene": "arm", "nenv": 4, "error": "ValueError: bad state"}],
    })
    table = bench_table.collect([str(path)])
    (row,) = table["scenes"]["arm"]["rows"]
    assert row["check"]["finite"] is False and row["check"]["qpos_max_abs_error"] is None
    assert row["check"]["status"] == "failed"
    assert row["errors"] == [{"kind": "check", "nenv": 4, "error": "ValueError: bad state"}]
    text = bench_table.render(table)
    assert "| r | 5.50 | 5.50 | 8 | 5.50 | 8 | 4 envs x 10 steps | n/a | 1 | no | - |" in text
    assert "- r, arm nenv 4, check: ValueError: bad state" in text


def test_settings_ignored_lists_are_deduplicated(tmp_path):
    path = _write(tmp_path / "r.json", {
        "schema": 1, "kind": "neuron_sim", "arguments": {},
        "runs": [_run("arm", 1, 10.0, ["a | b", "c"]), _run("arm", 2, 20.0, ["c"]), _run("arm", 4, 30.0)],
    })
    table = bench_table.collect([str(path)])
    assert table["scenes"]["arm"]["rows"][0]["ignored"] == ["a | b", "c"]
    assert "a \\| b; c" in bench_table.render(table)


def test_render_markdown(reports):
    table = bench_table.collect([str(reports["fused"]), f"plain={reports['default']}"], str(reports["baseline"]))
    text = bench_table.render(table)
    assert text.startswith("# Benchmark table\n")
    for heading in ("## Configurations", "## arm", "## boxstack", "## Environments", "## Errors",
                    "## Not available", "### MuJoCo CPU", "### fused"):
        assert heading + "\n" in text
    assert ("| Configuration | 1 | 64 | 1024 | 4096 | peak | nenv of peak | best eligible | nenv of best eligible | "
            "vs MuJoCo CPU | check | qpos max error | qvel max error | finite | settings ignored |") in text
    assert "| MuJoCo CPU | 1,000 | 40,000 | - | - | 40,000 | 64 | 40,000 | 64 | 1x | - | - | - | - | - |" in text
    assert ("| fused | - | 20,000 | 160,000 | 120,000 | 160,000 | 1024 | 160,000 | 1024 | 4x | 4 envs x 50 steps | "
            "0.0003 | 0.002 | yes | islands are on |") in text
    assert "| plain | - | 10,000 | - | - | 10,000 | 64 | 10,000 | 64 | 0.25x |" in text
    assert "| fused | error | - | - | - | - | withheld: baseline has no eligible run | not run |" in text
    assert "- fused, boxstack nenv 64, run: RuntimeError: device lost" in text
    assert "- host: chip-host" in text and "neuron_sim 0.1.0" in text and "nki" not in text.split("## Errors")[0]
    assert text.rstrip().endswith("None.")
    # The table section is the first in the file: the baseline row comes before the others.
    arm = text.split("## arm")[1].split("## boxstack")[0]
    assert arm.index("MuJoCo CPU") < arm.index("| fused") < arm.index("| plain")


def test_main_writes_markdown_and_json(reports, capsys):
    folder = reports["folder"]
    output = folder / "out" / "table.md"
    data = folder / "out" / "table.json"
    status = bench_table.main(["--baseline", str(reports["baseline"]), str(reports["fused"]),
                               str(folder / "absent.json"), "--output", str(output), "--json", str(data)])
    assert status == 0
    assert output.read_text(encoding="utf-8").startswith("# Benchmark table")
    table = json.loads(data.read_text(encoding="utf-8"))
    assert set(table) == {"schema", "kind", "baseline", "configs", "scenes", "environments", "missing"}
    assert set(table["scenes"]["arm"]["rows"][0]) == {"label", "rates", "states", "best", "best_nenv",
                                                      "eligible_best", "eligible_nenv", "vs_baseline",
                                                      "ratio_status", "check", "ignored", "errors"}
    assert table["missing"][0]["label"] == "absent"
    assert "2 report(s) read" in capsys.readouterr().out


def test_main_exits_2_when_nothing_was_read(tmp_path):
    output = tmp_path / "table.md"
    status = bench_table.main(["--baseline", str(tmp_path / "cpu.json"), str(tmp_path / "a.json"),
                               "--output", str(output)])
    assert status == 2
    text = output.read_text(encoding="utf-8")
    assert "No report was read." in text
    assert "- MuJoCo CPU:" in text and "- a:" in text


def test_main_requires_output():
    with pytest.raises(SystemExit) as stop:
        bench_table.main(["report.json"])
    assert stop.value.code == 2


# Eligibility: a run whose own diagnostics show a bad state cannot win the comparison -------------------------------

def _flagged_reports(tmp_path, cpu_nonfinite=0, finite=True):
    """The reviewer's case: a clean engine run at 128 and a faster one at 8192 that raised BAD_STATE."""
    cpu = _write(tmp_path / "cpu.json", {"schema": 1, "kind": "mujoco_cpu",
                                         "runs": [_cpu_run("arm", 128, 100.0, cpu_nonfinite)]})
    sim = _write(tmp_path / "sim.json", {
        "schema": 1, "kind": "neuron_sim",
        "runs": [_run("arm", 128, 200.0),
                 _run("arm", 8192, 500.0, flags_nonzero=1, flags_set={"BAD_STATE": 1})],
        "checks": [_check_record("arm", finite=finite)]})
    return bench_table.collect([str(sim)], str(cpu))


def test_flagged_run_keeps_its_rate_but_is_not_eligible(tmp_path):
    table = _flagged_reports(tmp_path)
    base, row = table["scenes"]["arm"]["rows"]
    assert (row["best"], row["best_nenv"]) == (500.0, 8192)              # the raw peak stays visible
    assert (row["eligible_best"], row["eligible_nenv"]) == (200.0, 128)
    assert row["states"] == {"128": "clean", "8192": "flagged"}
    assert row["vs_baseline"] == pytest.approx(2.0) and row["ratio_status"] == "ok"
    text = bench_table.render(table)
    assert "| sim | 200 | 500 (flagged) | 500 | 8192 | 200 | 128 | 2x | 4 envs x 50 steps |" in text


def test_ratio_is_withheld_when_the_only_baseline_run_is_not_finite(tmp_path):
    table = _flagged_reports(tmp_path, cpu_nonfinite=3)
    base, row = table["scenes"]["arm"]["rows"]
    assert base["states"] == {"128": "flagged", "8192": None} and base["eligible_best"] is None
    assert base["vs_baseline"] is None and base["ratio_status"] == "no eligible run"
    assert row["vs_baseline"] is None and row["ratio_status"] == "baseline has no eligible run"
    text = bench_table.render(table)
    assert "| MuJoCo CPU | 100 (flagged) | - | 100 | 128 | - | - | withheld: no eligible run |" in text
    assert "withheld: baseline has no eligible run" in text


def test_ratio_is_withheld_when_the_check_failed(tmp_path):
    table = _flagged_reports(tmp_path, finite=False)
    _, row = table["scenes"]["arm"]["rows"]
    assert row["check"]["status"] == "failed"
    assert row["vs_baseline"] is None and row["ratio_status"] == "check failed"


def test_ratio_is_withheld_when_no_check_ran_or_it_raised(tmp_path):
    cpu = _write(tmp_path / "cpu.json", {"schema": 1, "kind": "mujoco_cpu", "runs": [_cpu_run("arm", 8, 10.0)]})
    plain = _write(tmp_path / "plain.json", {"schema": 1, "kind": "neuron_sim", "runs": [_run("arm", 8, 20.0)]})
    raised = _write(tmp_path / "raised.json", {"schema": 1, "kind": "neuron_sim", "runs": [_run("arm", 8, 20.0)],
                                               "checks": [{"scene": "arm", "nenv": 4, "error": "E: x"}]})
    vague = _write(tmp_path / "vague.json", {"schema": 1, "kind": "neuron_sim", "runs": [_run("arm", 8, 20.0)],
                                             "checks": [_check_record("arm", finite=None)]})
    rows = {row["label"]: row for row in bench_table.collect(
        [str(plain), str(raised), str(vague)], str(cpu))["scenes"]["arm"]["rows"]}
    assert rows["plain"]["ratio_status"] == "check not run" and rows["plain"]["vs_baseline"] is None
    assert rows["raised"]["ratio_status"] == "check failed" and rows["raised"]["check"]["status"] == "failed"
    assert rows["vague"]["ratio_status"] == "check finite unknown" and rows["vague"]["check"]["finite"] is None


@pytest.mark.parametrize("kind, record, state", [
    ("neuron_sim", {"flags_set": {}, "nonfinite_envs": 0}, "clean"),
    ("neuron_sim", {"flags_set": {}}, "clean"),                                   # older report, BAD_STATE read
    ("neuron_sim", {"flags_set": {"BAD_STATE": 2}, "nonfinite_envs": 0}, "flagged"),
    ("neuron_sim", {"flags_set": {"CONTACT_OVERFLOW": 1}, "nonfinite_envs": 0}, "clean"),
    ("neuron_sim", {"flags_set": {}, "nonfinite_envs": 1}, "flagged"),
    ("neuron_sim", {"flags_set": None, "nonfinite_envs": 1}, "flagged"),
    ("neuron_sim", {"flags_set": None, "nonfinite_envs": 0}, "unknown"),         # flags could not be read
    ("neuron_sim", {}, "unknown"),
    ("neuron_sim", {"flags_set": {}, "nonfinite_envs": None}, "unknown"),        # state could not be read
    ("neuron_sim", {"flags_set": {"BAD_STATE": "1"}}, "unknown"),
    ("mujoco_cpu", {"nonfinite_envs": 0}, "clean"),
    ("mujoco_cpu", {"nonfinite_envs": 4}, "flagged"),
    ("mujoco_cpu", {}, "unknown"),
    ("mujoco_cpu", {"nonfinite_envs": True}, "unknown"),
])
def test_run_state(kind, record, state):
    assert bench_table.run_state(record, kind) == state


def test_run_without_diagnostics_is_shown_as_unknown(tmp_path):
    cpu = _write(tmp_path / "cpu.json", {"schema": 1, "kind": "mujoco_cpu", "runs": [_cpu_run("arm", 8, 10.0)]})
    old = {"scene": "arm", "nenv": 8, "env_steps_per_s": 30.0}
    sim = _write(tmp_path / "old.json", {"schema": 1, "kind": "neuron_sim", "runs": [old],
                                         "checks": [_check_record("arm")]})
    table = bench_table.collect([str(sim)], str(cpu))
    _, row = table["scenes"]["arm"]["rows"]
    assert row["states"] == {"8": "unknown"} and row["eligible_best"] is None
    assert row["ratio_status"] == "no eligible run"
    assert "| old | 30 (unknown) | 30 | 8 | - | - | withheld: no eligible run |" in bench_table.render(table)
