"""Condition-aware credit and quarantine rules, separate from construction G-levels."""
from .eval_source import CONDITIONS


def finalize(record):
    condition = record["condition"]
    required = CONDITIONS[condition][1]
    axes = record["axes"]
    spec_empirical = "spec.rs" in required and axes.get("spec_elaboration", {}).get("outcome") == "PROVED" and axes.get("spec_empirical", {}).get("outcome") == "PASS"
    formal = axes.get("spec_formal", {})
    spec_formal = spec_empirical and formal.get("verdict") == "EQUIVALENT" and all(formal.get("obligations", {}).get(k) == "PROVED" for k in ("A1", "A2", "B1", "B2"))
    proof = all(axes.get(k, {}).get("outcome") == "PROVED" for k in ("kernel_reference", "public_domain"))
    execution = all(axes.get(k, {}).get("outcome") == "PASS" for k in ("build", "ptx", "gpu", "sanitizer"))
    kernel = "kernel.rs" in required and proof and execution
    joint = set(required) == {"spec.rs", "kernel.rs"}
    own_proof = axes.get("kernel_submitted_spec", {}).get("outcome") == "PROVED"
    contradiction = proof and axes.get("gpu", {}).get("outcome") == "MISMATCH"
    defect = axes.get("spec_empirical", {}).get("outcome") == "BENCHMARK_DEFECT"
    record.update(spec_empirical_success=spec_empirical, spec_formal_success=spec_formal,
                  kernel_success=kernel, empirical_joint_success=joint and spec_empirical and own_proof and kernel,
                  formal_joint_success=joint and spec_formal and own_proof and kernel,
                  quarantine=contradiction or defect, quarantine_reason="formal-pass/runtime-contradiction" if contradiction else "benchmark witness defect" if defect else None)
    eligible = record.get("purpose") == "scored" and not record["quarantine"]
    # Separate numerators: empirical success is never silently called formal.
    record["formal_credit"] = eligible and (record["formal_joint_success"] if joint else spec_formal if "spec.rs" in required else kernel)
    record["empirical_credit"] = eligible and (record["empirical_joint_success"] if joint else spec_empirical if "spec.rs" in required else kernel)
    record["study_credit"] = record["formal_credit"]
    return record
