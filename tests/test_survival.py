import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results" / "survival_results.json"


@pytest.fixture(scope="module")
def res():
    assert R.exists(), "run python src/survival.py first"
    return json.load(open(R))


def test_split_sizes(res):
    assert res["n_train"] + res["n_test"] == res["n_total"] == 9105


def test_models_beat_random_ranking(res):
    for m in res["models"].values():
        assert m["harrell_c"] > 0.7


def test_no_leaky_predictors():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    src = (ROOT / "src" / "survival.py").read_text()
    num_cat = src.split("NUM = [")[1].split("COMPARATORS")[0]
    for leaky in ["avtisst", "hospdead", "slos", "charges", "totcst", "dnr", "surv2m", "surv6m", "prg2m", "prg6m", "sfdm2"]:
        assert f'"{leaky}"' not in num_cat, leaky
