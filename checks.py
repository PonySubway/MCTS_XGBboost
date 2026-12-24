"""Cross-build parity, bounded search, and stock model interoperability checks."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import xgboost as xgb


PARAMS = {"tree_method": "hist", "objective": "reg:absoluteerror", "device": "cpu", "nthread": 1,
          "eta": 1.0, "base_score": 0.0, "reg_lambda": 0.0, "min_child_weight": 1}


def fixture():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(230, 4)).astype(np.float32)
    x[::13, 0] = np.nan
    y = np.nan_to_num(x[:, 0]) * np.sign(x[:, 1]) + x[:, 2]
    return xgb.DMatrix(x, label=y, nthread=1)


def tree_depth(node):
    return 0 if "leaf" in node else 1 + max(map(tree_depth, node["children"]))


def deepest(model):
    return tree_depth(json.loads(model.get_dump(dump_format="json")[0]))


def train(data, **params):
    model = xgb.Booster({**PARAMS, **params}, [data])
    model.update(data, 0)
    return model


def stats(model):
    return json.loads(model.save_config())["learner"]["gradient_booster"]["updater"][0]["hist_lookahead_stats"]


def experiment(folder, data):
    control = xgb.train({**PARAMS, "max_depth": 2}, data, num_boost_round=30)
    archive = json.loads((folder / "stock.json").read_text())
    assert control.get_dump(dump_format="json") == archive["trees"]
    np.testing.assert_array_equal(control.predict(data), np.array(archive["pred"], dtype=np.float32))
    for depth in (2, 3, 4):
        x = np.asarray(list(product((0.0, 1.0), repeat=depth)), dtype=np.float32)
        y = np.where(x.sum(axis=1) % 2, 1.0, -1.0)
        d = xgb.DMatrix(x, label=y, nthread=1)
        for score in ("native", "exact_mae"):
            model = train(d, hist_split_score=score, hist_lookahead_depth=depth, max_depth=depth,
                          max_leaves=2**depth)
            assert deepest(model) == depth, (depth, score, model.get_dump())
            np.testing.assert_array_equal(model.predict(d), y)
            assert stats(model)["temporary_node_evaluations"] <= 256
            small = train(d, hist_split_score=score, hist_lookahead_depth=depth, max_depth=depth,
                          hist_lookahead_node_budget=1, max_leaves=2**depth)
            assert stats(small)["budget_hits"] == 1
            assert stats(small)["temporary_node_evaluations"] == 1
            assert deepest(small) <= 2
            constrained = train(d, hist_split_score=score, hist_lookahead_depth=depth,
                                max_depth=depth, max_leaves=3)
            assert constrained.get_dump()[0].count(":leaf=") <= 3
    x = np.arange(48, dtype=np.float32).reshape(-1, 1)
    ramp = xgb.DMatrix(x, label=x[:, 0], nthread=1)
    mdl = train(ramp, hist_split_score="exact_mae", hist_lookahead_depth=2, max_depth=4, max_leaves=16)
    assert deepest(mdl) > 2
    unsplit = xgb.DMatrix(np.zeros((4, 1)), label=[1, 2, 3, 4], nthread=1)
    for depth in (1, 2):
        stump = train(unsplit, objective="reg:squarederror", hist_lookahead_depth=depth, max_depth=2)
        np.testing.assert_allclose(stump.predict(unsplit), 2.5)
    rows = np.array([[0], [0], [0], [1], [1], [1], [np.nan], [np.nan]], dtype=np.float32)
    target = np.array([0, 1, 8, 15, 18, 90, 17, 19], dtype=np.float32)
    missing = xgb.DMatrix(rows, label=target, nthread=1)
    model = train(missing, hist_split_score="exact_mae", hist_lookahead_depth=1, max_depth=1)
    optimum = min(
        np.abs(target[left] - np.median(target[left])).sum()
        + np.abs(target[~left] - np.median(target[~left])).sum()
        for left in ((rows[:, 0] < 1), (rows[:, 0] < 1) | np.isnan(rows[:, 0]), np.isnan(rows[:, 0]))
    )
    np.testing.assert_allclose(np.abs(target - model.predict(missing)).sum(), optimum)
    exported = xgb.train({**PARAMS, "max_depth": 2, "hist_lookahead_depth": 2,
                          "hist_split_score": "exact_mae"}, data, num_boost_round=30)
    for ext in ("json", "ubj"):
        exported.save_model(folder / f"lookahead.{ext}")
    (folder / "experimental_predictions.json").write_text(json.dumps(exported.predict(data).tolist()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("control", "experiment", "reload"))
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    data = fixture()
    if args.mode == "control":
        args.folder.mkdir(parents=True, exist_ok=True)
        model = xgb.train({**PARAMS, "max_depth": 2}, data, num_boost_round=30)
        (args.folder / "stock.json").write_text(json.dumps({"trees": model.get_dump(dump_format="json"),
                                                             "pred": model.predict(data).tolist()}))
    elif args.mode == "experiment":
        experiment(args.folder, data)
    else:
        expected = np.array(json.loads((args.folder / "experimental_predictions.json").read_text()), dtype=np.float32)
        for ext in ("json", "ubj"):
            restored = xgb.Booster(model_file=args.folder / f"lookahead.{ext}")
            np.testing.assert_allclose(restored.predict(data), expected, rtol=1e-6, atol=1e-6)
    print(f"{args.mode}: passed ({xgb.build_info()['libxgboost']})")


if __name__ == "__main__":
    main()
