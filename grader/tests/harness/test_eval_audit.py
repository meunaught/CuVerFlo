from pathlib import Path
from kbv.eval_audit import audit, encode
from kbv.eval_f32 import F32, ZERO

ROOT = Path(__file__).resolve().parents[2]
SOURCE = next((ROOT / "entries").glob("L1-019-*/spec/spec.rs")).read_text()


def corpus():
    return {"valid_inputs": [{"id": "signed-zero", "arguments": encode([[F32(0x80000000)]])}],
            "legitimate_pairs": [{"id": "negative", "arguments": encode([[F32(0xbf800000)], [ZERO]])}],
            "invalid_pairs": [{"id": "wrong-negative", "arguments": encode([[F32(0xbf800000)], [F32(0xbf800000)]])}],
            "not_applicable": {"invalid_inputs": "ReLU admits every sequence of float32 values"}}


def test_gold_four_buckets_and_weak_overstrong_controls():
    assert audit(SOURCE, SOURCE, corpus())["outcome"] == "PASS"
    weak = SOURCE.replace("bits(y[i]) == relu_bits(x[i])", "true")
    result = audit(SOURCE, weak, corpus())
    assert result["outcome"] == "FAIL"
    assert result["buckets"]["invalid_pairs"]["cases"][0]["outcome"] == "WITNESS"
    narrow = SOURCE.replace("    true\n", "    false\n")
    assert audit(SOURCE, narrow, corpus())["buckets"]["valid_inputs"]["cases"][0]["outcome"] == "WITNESS"
    strong = SOURCE.replace("bits(y[i]) == relu_bits(x[i])", "false")
    assert audit(SOURCE, strong, corpus())["buckets"]["legitimate_pairs"]["cases"][0]["outcome"] == "WITNESS"


def test_invalid_output_independently_certified_and_equivalent_mutation_quarantined():
    c = corpus()
    c["invalid_pairs"][0]["arguments"] = encode([[F32(0xbf800000)], [ZERO]])
    assert audit(SOURCE, SOURCE, c)["outcome"] == "BENCHMARK_DEFECT"
    c["invalid_pairs"] = []
    assert audit(SOURCE, SOURCE, c)["outcome"] == "INCOMPLETE"


def test_unknown_predicate_and_resource_exhaustion_never_pass():
    candidate = SOURCE.replace("bits(y[i]) == relu_bits(x[i])", "mystery(y[i])")
    assert audit(SOURCE, candidate, corpus())["outcome"] == "INCOMPLETE"
    assert audit(SOURCE, SOURCE, corpus(), limits={"max_steps": 1})["outcome"] == "INCOMPLETE"


def test_known_failure_survives_later_missing_bucket():
    c = corpus()
    c["invalid_pairs"] = []
    narrow = SOURCE.replace("    true\n", "    false\n")
    assert audit(SOURCE, narrow, c)["outcome"] == "FAIL"


def test_benchmark_defect_survives_later_missing_bucket():
    c = corpus()
    c["legitimate_pairs"][0]["arguments"] = encode([[F32(0xbf800000)], [F32(0xbf800000)]])
    c["invalid_pairs"] = []
    assert audit(SOURCE, SOURCE, c)["outcome"] == "BENCHMARK_DEFECT"
