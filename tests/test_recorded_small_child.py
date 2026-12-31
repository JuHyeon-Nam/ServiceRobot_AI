"""Recompute the published Training diagnostics without private models or sensor data."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

EXP = Path(__file__).resolve().parents[1] / "docs/experiments"
ROOT = EXP / "diagnosis-small-child-20261231"
OLD = EXP / "diagnosis-min-child-20261228"
ROUNDS = EXP / "diagnosis-rare-rounds-20261229"
FIRST = EXP / "diagnosis-first-leaves-20261230"
LEAVES = EXP / "diagnosis-leaf-budget-20261225"
HELD = EXP / "diagnosis-score-ranks-20261226"
FIT = EXP / "diagnosis-fit-ranks-20261227"
MODES = ("control", "child20")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def events(path):
    return [json.loads(line) for line in (path / "training_events.jsonl").read_bytes().splitlines()]


def test_training_only_lineage():
    plan, report, paired = (read(ROOT / p) for p in ("run_plan.json", "child_report.json", "paired_counts.json"))
    prior = read(OLD / "run_plan.json")
    for item in (plan, report, paired):
        assert item["diagnostic_only"]
        assert not any(item[k] for k in ("official_validation_evaluated", "operating_model_evaluated",
                                        "automatic_selection", "automatic_promotion"))
    assert report["completed_fits"] == plan["planned_fits"] == 4 and report["input_hashes_unchanged"]
    assert [v["split_seed"] for v in plan["partitions"]] == [100, 2026]
    assert plan["parameters"]["control"]["min_child_samples"] == 40
    assert plan["parameters"]["control"] == prior["parameters"]["control"]
    assert plan["parameters"]["child20"] == {**prior["parameters"]["control"], "min_child_samples": 20}
    assert plan["weight_mode"] == "sqrt_balanced" and plan["normal_ratio"] is None
    assert not any(plan[k] for k in ("fit_eval_set", "early_stopping", "parameter_search", "threshold_changed"))
    assert paired["columns"] == ["actual", *MODES, "windows"]
    assert paired["class_order"] == plan["class_order"] == prior["class_order"]
    assert paired["run_rule"] == plan["run_rule"] == {**prior["run_rule"],
                                                      "transition_axes": list(MODES)}
    assert "leaves31" not in json.dumps(paired)
    assert paired["fit_rule"]["cell_axes"] == paired["columns"]
    assert paired["fit_rule"]["weighting"] == "none" and not plan["fit_weighted_counts"]
    assert plan["fit_batch_rows"] == 4096 and plan["replay_threads"] == 2
    hashes = plan["lineage_sha256"]
    for k, digest in hashes.items():
        source, _, filename = k.partition("/")
        public = {"published": LEAVES, "held": HELD, "public": OLD, "prior": ROUNDS}
        if source in public:
            assert digest == sha(public[source] / filename)
        if k in prior["lineage_sha256"]:
            assert digest == prior["lineage_sha256"][k]
    assert hashes["fit_report"] == sha(FIT / "fit_ranks_report.json")
    assert hashes["fit_plan"] == sha(FIT / "run_plan.json")
    assert hashes["first_report"] == sha(FIRST / "first_leaves_report.json")
    assert hashes["first_plan"] == sha(FIRST / "run_plan.json")
    assert plan["previous_models_sha256"] == {
        f"split-{seed}/{mode}/full.lgb.txt": read(OLD / f"split-{seed}/{mode}/full.json")["model_sha256"]
        for seed in (100, 2026) for mode in ("control", "child160")}
    assert paired["first_rule"] == plan["first_round"] == read(FIRST / "run_plan.json")["rule"]
    assert "child160" not in json.dumps(paired)
    assert paired["script_sha256"] == sha(EXP.parents[1] / "src/audit_small_child.py")
    log = events(ROOT)
    assert [v["event"] for v in log] == ["run_started", "partition_completed", "partition_completed", "run_completed"]
    assert log[0]["plan_sha256"] == report["plan_sha256"] == sha(ROOT / "run_plan.json")
    assert log[-1]["report_sha256"] == paired["report_sha256"] == sha(ROOT / "child_report.json")
    for part, old, item, event, pair in zip(plan["partitions"], prior["partitions"], report["completed_partitions"],
                                            log[1:-1], paired["partitions"], strict=True):
        assert all(old[k] == v for k, v in part.items()) and not part["holdout_support"]["sufficient_support"]
        assert set(part["fit_assets"]).isdisjoint(part["holdout_assets"])
        assert part["fit_rows"] + part["holdout_rows"] == 807665
        assert part["split_seed"] == pair["split_seed"] == item["split_seed"]
        assert part["holdout_index_sha256"] == pair["holdout_index_sha256"]
        assert hashes[f"fit_{part['split_seed']}"] == sha(FIT / f"split-{part['split_seed']}.json")
        assert all(event[k] == v for k, v in item.items())
        assert item["report_sha256"] == sha(ROOT / item["report_file"])
        assert pair["both_metrics_reproduced"] and pair["control_runs_reproduced"] and pair["control_fit_reproduced"]


@pytest.mark.parametrize("index", [0, 1])
def test_native_models_and_actual_sizes(index):
    plan = read(ROOT / "run_plan.json")
    part = plan["partitions"][index]
    name = f"split-{part['split_seed']}"
    rows = read(ROOT / name / "child_partition.json")["experiments"]
    prior = read(OLD / name / "child_partition.json")["experiments"]["control"]
    base = rows["control"]
    for key in ("model_sha256", "holdout_metrics", "native_parameters", "per_robot_class_metrics"):
        assert base[key] == prior[key]
    assert rows["child20"]["native_parameters"] == {**base["native_parameters"], "min_data_in_leaf": 20}
    sizes = read(ROOT / "paired_counts.json")["partitions"][index]["tree_sizes"]
    limit = 63
    for mode in MODES:
        folder, row = ROOT / name / mode, rows[mode]
        assert row["manifest_sha256"] == sha(folder / "full.json")
        assert all(v == row[k] for k, v in read(folder / "full.json").items())
        assert row["sample_weight_sha256"] == part["sample_weight_sha256"]
        assert row["feature_policy"] == plan["feature_policy"] and row["parameters"] == plan["parameters"][mode]
        start, end = events(folder)
        assert start["event"] == "fit_started" and end["event"] == "fit_completed"
        assert end["model_sha256"] == row["model_sha256"] and row["reloaded_scores_match"]
        assert row["actual_iterations"] == end["actual_iterations"] == plan["rounds"] == 80
        assert row["native_parameters"]["num_leaves"] == limit
        hist = sizes[mode]["leaf_histogram"]
        assert all(1 <= int(k) <= limit and v > 0 for k, v in hist.items())
        assert sum(hist.values()) == sizes[mode]["trees"] == 720
        assert hist.get(str(limit), 0) == sizes[mode]["at_limit"]


@pytest.mark.parametrize("index", [0, 1])
def test_rebuild_scores_and_robot_exclusions(index):
    paired = read(ROOT / "paired_counts.json")
    names = paired["class_order"]
    pair = paired["partitions"][index]
    rows = read(ROOT / f"split-{pair['split_seed']}/child_partition.json")["experiments"]
    n = names.index("정상")
    table = pair["by_robot"]
    assert len(table) == 5
    for robot in [None, *table]:
        y, b, c, w = np.array(sum(table.values(), []) if robot is None else table[robot]).T
        assert np.all(w > 0)
        for mode, pred in zip(MODES, (b, c)):
            row = rows[mode]
            metrics = row["holdout_metrics"]
            per_class = metrics["per_class"] if robot is None else row["per_robot_class_metrics"][robot]
            if robot is not None:
                metrics = metrics["asset_error_analysis"]["per_asset"][robot]
            ids = np.arange(9)
            cm = confusion_matrix(y, pred, labels=ids, sample_weight=w)
            np.testing.assert_array_equal(cm, metrics["confusion_matrix"])
            p, r, f, support = precision_recall_fscore_support(y, pred, labels=ids, sample_weight=w, zero_division=0)
            for i, name in enumerate(names):
                cell = per_class[name]
                assert cell["support"] == support[i]
                for k, value, divisor in [("precision", p[i], cm[:, i].sum()), ("recall", r[i], support[i]),
                                          ("f1-score", f[i], support[i] + cm[:, i].sum())]:
                    if robot is not None and not divisor:
                        assert cell[k] is None
                    else:
                        assert cell[k] == pytest.approx(value)
            if robot is None:
                assert metrics["macro_f1"] == round(float(f.mean()), 6)
                assert metrics["accuracy"] == round(float(cm.trace() / w.sum()), 6)
                assert metrics["normal_false_alarm_rate"] == round(float(w[(y == n) & (pred != n)].sum() / w[y == n].sum()), 6)
                assert metrics["fault_miss_rate"] == round(float(w[(y != n) & (pred == n)].sum() / w[y != n].sum()), 6)
            cells = pair["robot_fault_totals"][robot] if robot else pair["fault_outcomes"]["all_faults"]
            for k, mask in (("miss", pred == n), ("correct", y == pred), ("wrong_type", (pred != n) & (pred != y))):
                count = w[(y != n) & mask].sum()
                assert cells[mode][k] == count
                assert cells[mode][k + "_rate"] == (count / cells["support"] if cells["support"] else None)
        keep = [entry for key, entries in table.items() if key != robot for entry in entries]
        y, b, c, w = np.array(keep).T
        subset = pair["sensitivity"]["exclude_one"][robot] if robot else pair["sensitivity"]["full"]
        scores = [f1_score(y, pred, labels=np.arange(9), sample_weight=w, average="macro", zero_division=0)
                  for pred in (b, c)]
        assert subset["delta"]["macro_f1"] == pytest.approx(scores[1] - scores[0])
        if robot is None:
            # Class contributions are algebraic, not performance on a redefined task.
            diff = np.subtract(*[f1_score(y, z, labels=np.arange(9), sample_weight=w, average=None, zero_division=0)
                                 for z in (c, b)])
            np.testing.assert_allclose(diff, [subset["per_class"][k]["delta_f1"] for k in names], atol=1e-12)
            assert diff.sum() / len(names) == pytest.approx(subset["delta"]["macro_f1"])
        transitions = subset["transitions"]
        resolved = (y != n) & (b == n) & (c != n)
        assert transitions["changed"] == w[b != c].sum()
        assert transitions["miss_new"] == w[(y != n) & (b != n) & (c == n)].sum()
        assert transitions["miss_resolved"] == w[resolved].sum()
        assert transitions["miss_resolved_to_correct_type"] == w[resolved & (y == c)].sum()


def check_runs(block, old):
    assert block["control"] == old["control"]
    assert block["runs"] == old["runs"] and block["windows"] == old["windows"]
    matrix = np.array(block["transitions"])
    assert matrix.dtype.kind in "iu" and matrix.sum() == block["runs"] and (matrix >= 0).all()
    for axis, mode in enumerate(MODES):
        row = block[mode]
        if "alarmed_runs" in row:
            expected = [block["runs"] - row["alarmed_runs"], row["alarmed_runs"]]
        else:
            expected = [row["all_missed_runs"], row["wrong_only_runs"], row["typed_runs"]]
        np.testing.assert_array_equal(matrix.sum(1 - axis), expected)


@pytest.mark.parametrize("index", [0, 1])
def test_same_run_boundaries_and_transitions(index):
    pair = read(ROOT / "paired_counts.json")["partitions"][index]
    prior = read(OLD / "paired_counts.json")["partitions"][index]["runs"]
    runs = pair["runs"]
    for key in ("normal", "fault"):
        total = runs["overall"][key]
        check_runs(total, prior["overall"][key])
        for scope in ("by_robot", "by_length"):
            assert runs[scope].keys() == prior[scope].keys()
            for label, stats in runs[scope].items():
                check_runs(stats[key], prior[scope][label][key])
            matrix = sum(np.array(stats[key]["transitions"]) for stats in runs[scope].values())
            np.testing.assert_array_equal(matrix, total["transitions"])
    for label, block in runs["by_class"].items():
        check_runs(block, prior["by_class"][label])
        cells = []
        for robot, stats in runs["by_robot"].items():
            if label in stats["by_class"]:
                cell = stats["by_class"][label]
                check_runs(cell, prior["by_robot"][robot]["by_class"][label])
                cells.append(np.array(cell["transitions"]))
        np.testing.assert_array_equal(sum(cells), block["transitions"])


def matrices(cells):
    y, b, c, w = np.asarray(cells).T
    assert (w > 0).all() and w.dtype.kind in "iu"
    return {k: confusion_matrix(y, pred, labels=np.arange(9), sample_weight=w)
            for k, pred in zip(MODES, (b, c), strict=True)}


@pytest.mark.parametrize("index", [0, 1])
def test_fit_counts_are_separate_and_control_matches(index):
    pair = read(ROOT / "paired_counts.json")["partitions"][index]
    part = read(ROOT / "run_plan.json")["partitions"][index]
    fit = pair["fit"]
    prior = read(FIT / f"split-{part['split_seed']}.json")
    names = read(ROOT / "run_plan.json")["class_order"]
    assert fit["windows"] == prior["windows"] == part["fit_rows"]
    assert set(fit["by_robot"]) == set(part["fit_assets"]) == set(prior["by_robot"])
    assert set(fit["by_robot"]).isdisjoint(pair["by_robot"])
    total = {k: np.zeros((9, 9), dtype=np.int64) for k in MODES}
    for robot, group in fit["by_robot"].items():
        old = prior["by_robot"][robot]
        cms = matrices(group["paired_counts"])
        np.testing.assert_array_equal(cms["control"], matrices(old["paired_counts"])["control"])
        assert group["by_class"].keys() == old["by_class"].keys()
        for mode, cm in cms.items():
            total[mode] += cm
            for i, name in enumerate(names):
                if name not in group["by_class"]:
                    assert not cm[i].sum()
                    continue
                cell = group["by_class"][name]
                assert cell["control"] == old["by_class"][name]["control"]
                sole, tied = (np.asarray(cell[mode][key]) for key in ("sole", "tied"))
                assert sole[0] <= cm[i, i] <= sole[0] + tied[0]
                assert (sole + tied).sum() == cell["windows"] == cm[i].sum()
    for mode in MODES:
        np.testing.assert_array_equal(total[mode], fit["confusion_matrix"][mode])
        assert total[mode].sum() == part["fit_rows"]
        for i, name in enumerate(names):
            cell = fit["by_class"][name]
            assert cell["windows"] == total[mode][i].sum()
            assert cell["control"] == prior["by_class"][name]["control"]
            for key in ("sole", "tied"):
                ranks = sum(np.asarray(r["by_class"][name][mode][key]) for r in fit["by_robot"].values()
                            if name in r["by_class"])
                np.testing.assert_array_equal(ranks, cell[mode][key])


@pytest.mark.parametrize("index", [0, 1])
def test_first_round_routes_and_fit_only_weights(index):
    plan = read(ROOT / "run_plan.json")
    pair = read(ROOT / "paired_counts.json")["partitions"][index]
    seed, names = pair["split_seed"], plan["class_order"]
    old = FIRST / f"split-{seed}.json"
    assert sha(old) == plan["lineage_sha256"][f"first_{seed}"]
    assert pair["control_first_reproduced"]
    assert pair["first_round"]["control"] == read(old)["by_mode"]["control"]
    target = names.index("E-RBT-N")
    fit = {robot: data["paired_counts"] for robot, data in pair["fit"]["by_robot"].items()}
    support = np.asarray(pair["fit"]["confusion_matrix"]["control"]).sum(axis=1)
    np.testing.assert_array_equal(support, read(old)["fit_support"])
    weights = np.minimum(10., np.sqrt(support.sum() / (len(names) * support)))
    weights /= np.average(weights, weights=support)
    for mode in MODES:
        record = pair["first_round"][mode]
        assert len(record["leaf_counts"]) == len(names)
        for scope, table in (("fit", fit), ("holdout", pair["by_robot"])):
            counts = Counter()
            for robot, _, _, prediction, n in record["routes"][scope]:
                assert 0 <= prediction < len(names) and n > 0
                counts[robot] += n
            expected = {r: sum(n for y, _, _, n in rows if y == target) for r, rows in table.items()}
            assert dict(counts) == {r: n for r, n in expected.items() if n}
        for col, tree in enumerate(("E-RBT-N", "정상"), 1):
            leaves = {leaf["leaf_index"]: leaf for leaf in record["trees"][tree]}
            visits = {}
            for scope, rows in record["routes"].items():
                visits[scope] = Counter()
                for row in rows:
                    visits[scope][row[col]] += row[-1]
            assert len(leaves) == len(record["trees"][tree])
            assert set(leaves) == set(visits["fit"]) | set(visits["holdout"])
            for key, leaf in leaves.items():
                assert 0 <= key < record["leaf_counts"][names.index(tree)]
                freq = np.asarray(leaf["fit_class_counts"])
                assert freq.sum() == leaf["fit_rows"] and freq[target] == visits["fit"][key]
                assert leaf["holdout_target_rows"] == visits["holdout"][key]
                assert leaf["fit_target_robots"] == len({r[0] for r in record["routes"]["fit"] if r[col] == key})
                np.testing.assert_allclose(freq * weights, leaf["fit_class_weight_sums"], rtol=1e-9)
                assert leaf["fit_weight_sum"] == pytest.approx(freq @ weights)
