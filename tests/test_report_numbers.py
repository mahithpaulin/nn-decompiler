"""Check that the numbers quoted in REPORT.md are the numbers in results/.

A report is only worth as much as its numbers, so this test re-reads every
artifact the report cites and asserts the figures agree.  If a phase is re-run
and a number changes, this fails and the report has to be updated rather than
left quietly wrong.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = ROOT / "REPORT.md"


def load(path: Path):
    return json.loads(path.read_text())


def report_text() -> str:
    return REPORT.read_text()


def check(name: str, condition: bool, detail: str = "") -> bool:
    status = "OK  " if condition else "FAIL"
    print(f"[{status}] {name}{(' -- ' + detail) if detail else ''}")
    return condition


def main() -> int:
    text = report_text()
    ok = True

    # ---- phase 1 -----------------------------------------------------------
    p1 = load(RESULTS / "phase1" / "phase1_report.json")
    for model, expected_params in (("toy", 10), ("hardwired_contract", 1001)):
        entry = p1[model]
        ok &= check(f"phase1 {model} dense params == {expected_params}", entry["dense_parameters"] == expected_params,
                    str(entry["dense_parameters"]))
        ok &= check(f"phase1 {model} round trip exact", bool(entry["round_trip_wire_exact"]))
        ok &= check(f"phase1 {model} params in report", f"{expected_params:,}" in text)

    # ---- phase 2 -----------------------------------------------------------
    p2 = load(RESULTS / "phase2" / "phase2_report.json")
    composite = p2["composite"]
    ok &= check("phase2 composite call sequence identical", bool(composite["call_sequence_identical"]))
    ok &= check("phase2 composite round trip exact", bool(composite["functional"]["round_trip_exact"]))
    corpus = p2["corpus"]
    ok &= check("phase2 corpus size == 200", corpus["trials"] == 200, str(corpus["trials"]))
    ok &= check("phase2 corpus wire-exact", corpus["wire_round_trip_exact"] == corpus["trials"])
    ok &= check("phase2 corpus function-exact", corpus["bitwise_functional_exact"] == corpus["trials"])
    ok &= check("phase2 corpus label-identical == 189", corpus["op_sequence_identical"] == 189,
                str(corpus["op_sequence_identical"]))
    ok &= check("phase2 corpus in report", "200" in text and "189" in text)

    # ---- phase 3 -----------------------------------------------------------
    p3 = load(RESULTS / "phase3" / "phase3_report.json")
    p3sum = load(RESULTS / "checkpoints" / "phase3" / "phase3_summary.json")
    mlp = p3["models"]["mlp_mnist"]
    ok &= check("phase3 mlp_mnist params == 235146", mlp["parameters"] == 235146, str(mlp["parameters"]))
    ok &= check("phase3 mlp_mnist test accuracy == 0.9761",
                abs(p3sum["mnist_mlp"]["test_acc"] - 0.9761) < 5e-5, str(p3sum["mnist_mlp"]["test_acc"]))
    ok &= check("phase3 mlp_mnist recovered program == 1312 bytes", mlp["structural_code_bytes"] == 1312,
                str(mlp["structural_code_bytes"]))
    for model in ("mlp_mnist", "mlp_mnist_small", "mlp_bool"):
        perm = p3["models"][model]["permutation"]
        ok &= check(f"phase3 {model} canonical forms identical under permutation",
                    bool(perm["canonical_forms_identical"]))
        ok &= check(f"phase3 {model} raw fingerprints differ", bool(perm["raw_fingerprints_differ"]))
        mot = p3["models"][model]["motif_coverage"]
        ok &= check(f"phase3 {model} motif fraction == 0", mot["motif_fraction"] == 0.0, str(mot["motif_fraction"]))
    for shape, ctrl in p3["null_control"].items():
        ok &= check(f"phase3 null control {shape} motif fraction == 0", ctrl["mean_motif_fraction"] == 0.0)
    truth = p3["models"]["mlp_bool"]["truth_table"]
    ok &= check("phase3 truth table 16 entries", truth["table_entries"] == 16)
    ok &= check("phase3 truth table 0 mismatches", truth["mismatches"] == 0)
    ok &= check("phase3 truth table 821 bytes", truth["code_bytes"] == 821, str(truth["code_bytes"]))
    ok &= check("phase3 truth table compression == 45.1x", abs(truth["compression_vs_parameters"] - 45.1) < 0.1,
                str(truth["compression_vs_parameters"]))

    # ---- phase 3b ----------------------------------------------------------
    p3b = load(RESULTS / "phase3b" / "phase3b_report.json")
    ok &= check("phase3b compiled call sequence identical", bool(p3b["compiled"]["call_sequence_identical"]))
    ok &= check("phase3b compiled 7 motif calls", p3b["compiled"]["functional"]["bitwise_equal"] == 64)
    ok &= check("phase3b distilled has 0 motif calls", p3b["distilled"]["motif_calls"] == {})
    ok &= check("phase3b same function", bool(p3b["conclusion"]["same_function"]))

    # ---- phase 4 -----------------------------------------------------------
    p4 = load(RESULTS / "phase4" / "phase4_report.json")["models"]
    expected_params = {
        "cnn_mnist": 824458,
        "cnn_mnist_wide": 1554954,
        "cnn_mnist_bigkernel": 858506,
        "cnn_cifar10": 278762,
    }
    for model, params in expected_params.items():
        entry = p4[model]
        ok &= check(f"phase4 {model} params == {params}", entry["parameters"] == params, str(entry["parameters"]))
        ok &= check(f"phase4 {model} emitted program is exact", entry["forward_max_abs_error"] == 0.0,
                    str(entry["forward_max_abs_error"]))
        ok &= check(f"phase4 {model} argmax agreement == 1.0", entry["forward_argmax_agreement"] == 1.0)
        kinds = entry["motif_coverage"]["kind_histogram"]
        ok &= check(f"phase4 {model} zero motif calls", set(kinds) <= {"relu", "lin"}, str(kinds))
        ok &= check(f"phase4 {model} params in report", f"{params:,}" in text)
    for model in ("cnn_mnist", "cnn_mnist_bigkernel", "cnn_mnist_wide"):
        ts = p4[model].get("test_sample")
        ok &= check(f"phase4 {model} test sample present", ts is not None)
        if ts:
            ok &= check(f"phase4 {model} decompiled accuracy == reference", ts["decompiled_accuracy"] == ts["reference_accuracy"])
            ok &= check(f"phase4 {model} prediction agreement == 1.0", ts["prediction_agreement"] == 1.0)
            ok &= check(f"phase4 {model} logit error == 0.0", ts["logit_max_abs_error"] == 0.0)
            pct = f"{ts['decompiled_accuracy'] * 100:.2f}%"
            ok &= check(f"phase4 {model} accuracy {pct} in report", pct in text)
    gabor = p4["cnn_mnist"]["gabor"]
    ok &= check("phase4 gabor mean rel rmse ~0.645", abs(gabor["mean_relative_rmse"] - 0.645) < 5e-4,
                str(gabor["mean_relative_rmse"]))
    ok &= check("phase4 gabor band limited == 2", gabor["band_limited_filters"] == 2)
    dct = p4["cnn_mnist"]["haar_semantics"]
    ok &= check("phase4 dct inverse is exact", dct["max_dct_inverse_error"] < 1e-12, str(dct["max_dct_inverse_error"]))
    ok &= check("phase4 dct top3 energy ~78.6%", abs(dct["mean_energy_in_top3_dct"] - 0.786) < 5e-4,
                str(dct["mean_energy_in_top3_dct"]))

    # ---- report hygiene ----------------------------------------------------
    ok &= check("report has no placeholder text", not re.search(r"TBD|TODO|XXX|placeholder", text, re.I))
    ok &= check("report mentions phase 3b", "5.5" in text and "representation, not the function" in text)

    print("\nREPORT NUMBERS OK" if ok else "\nREPORT NUMBERS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
