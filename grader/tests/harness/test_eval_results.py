from copy import deepcopy
import pytest
from kbv.eval_results import finalize
from kbv.eval_source import CONDITIONS


def record(condition="E1-E", purpose="scored"):
    axes = {k: {"outcome": "PASS"} for k in ("build", "ptx", "gpu", "sanitizer")}
    axes.update({k: {"outcome": "PROVED"} for k in ("kernel_reference", "kernel_submitted_spec", "public_domain", "spec_elaboration")})
    axes.update(spec_empirical={"outcome": "PASS"}, spec_formal={"verdict": "EQUIVALENT", "obligations": {k: "PROVED" for k in ("A1", "A2", "B1", "B2")}})
    return {"condition": condition, "purpose": purpose, "axes": axes}


def test_formal_and_empirical_joint_success_are_distinct():
    r = finalize(record())
    assert r["formal_joint_success"] and r["empirical_joint_success"] and r["study_credit"]
    r = record(); r["axes"]["spec_formal"] = {"verdict": "UNKNOWN"}
    r = finalize(r)
    assert r["empirical_joint_success"] and not r["formal_joint_success"] and not r["formal_credit"]


@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_all_seven_conditions_only_require_assigned_artifacts(condition):
    r = record(condition)
    if condition.endswith("-S"):
        for k in ("kernel_reference", "public_domain", "kernel_submitted_spec", "build", "ptx", "gpu", "sanitizer"): r["axes"][k] = {"outcome": "NOT_APPLICABLE"}
    if condition.endswith("-K") or condition == "E3":
        for k in ("spec_elaboration", "spec_empirical", "spec_formal", "kernel_submitted_spec"): r["axes"][k] = {"outcome": "NOT_APPLICABLE"}
    assert finalize(r)["study_credit"]


@pytest.mark.parametrize("axis,outcome", [("spec_empirical", "FAIL"), ("kernel_submitted_spec", "UNESTABLISHED"), ("public_domain", "UNESTABLISHED"), ("gpu", "SKIP"), ("sanitizer", "INFRA_BLOCKED")])
def test_wrong_self_consistent_or_unestablished_pair_gets_no_joint_credit(axis, outcome):
    r = record();r["axes"][axis] = {"outcome": outcome}
    r = finalize(r)
    assert not r["empirical_joint_success"] and not r["formal_joint_success"]


def test_runtime_contradiction_quarantined_and_development_never_scored():
    r = record();r["axes"]["gpu"]["outcome"] = "MISMATCH"
    assert finalize(r)["quarantine"]
    r = finalize(record(purpose="development"))
    assert r["formal_joint_success"] and not r["study_credit"] and not r["empirical_credit"]
