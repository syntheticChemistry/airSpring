// SPDX-License-Identifier: AGPL-3.0-or-later
//! Execute the FAO-56 composition against the committed benchmark.
//!
//! Prints one JSON object: the three reference receipts, a changed-input
//! receipt, and pass/fail against the paper's printed tolerances.

use airspring_barracuda::eco::evapotranspiration::{Fao56Request, compose_fao56};

fn main() {
    let bench: serde_json::Value = serde_json::from_str(include_str!(
        "../../../control/fao56/benchmark_fao56.json"
    ))
    .expect("committed benchmark");

    let keys = [
        "example_17_bangkok_monthly",
        "example_18_uccle_daily",
        "example_20_lyon_missing_data",
    ];
    let mut checks = Vec::new();
    let mut receipts = serde_json::Map::new();
    for key in keys {
        let example = &bench[key];
        let mut inputs = example["inputs"].clone();
        inputs["site"] = serde_json::Value::String(key.to_owned());
        let req: Fao56Request = serde_json::from_value(inputs).expect("request");
        let receipt = compose_fao56(&req).expect("composition");
        let expected = example["expected_et0_mm_day"].as_f64().expect("expected");
        let tol = example["tolerance_mm_day"].as_f64().expect("tolerance");
        let diff = (receipt.et0_mm_day - expected).abs();
        checks.push(serde_json::json!({
            "site": key,
            "et0_mm_day": receipt.et0_mm_day,
            "expected_et0_mm_day": expected,
            "tolerance_mm_day": tol,
            "abs_diff": diff,
            "pass": diff <= tol,
            "soil_heat": receipt.soil_heat,
            "G_mj_m2_day": receipt.g_mj_m2_day,
        }));
        receipts.insert(key.to_owned(), serde_json::to_value(&receipt).expect("receipt"));
    }

    let mut changed_inputs = bench["example_17_bangkok_monthly"]["inputs"].clone();
    changed_inputs["site"] = serde_json::json!("bangkok_sunshine_4_wind_1");
    changed_inputs["sunshine_hours"] = serde_json::json!(4.0);
    changed_inputs["u2_m_s"] = serde_json::json!(1.0);
    let changed_req: Fao56Request =
        serde_json::from_value(changed_inputs).expect("changed request");
    let changed = compose_fao56(&changed_req).expect("changed composition");
    let baseline = receipts["example_17_bangkok_monthly"]["et0_mm_day"]
        .as_f64()
        .expect("baseline");
    let changed_differs = (changed.et0_mm_day - baseline).abs() > 0.2;

    let all_pass = checks.iter().all(|row| row["pass"].as_bool() == Some(true)) && changed_differs;
    let report = serde_json::json!({
        "method": "fao56_penman_monteith",
        "arithmetic": "f64",
        "benchmark": "control/fao56/benchmark_fao56.json",
        "checks": checks,
        "changed_inputs": {
            "site": "bangkok_sunshine_4_wind_1",
            "sunshine_hours": 4.0,
            "u2_m_s": 1.0,
            "et0_mm_day": changed.et0_mm_day,
            "rs_mj_m2_day": changed.rs_mj_m2_day,
            "G_mj_m2_day": changed.g_mj_m2_day,
            "differs_from_baseline": changed_differs,
        },
        "receipts": receipts,
        "pass": all_pass,
    });
    println!("{}", serde_json::to_string_pretty(&report).expect("report"));
    if !all_pass {
        std::process::exit(1);
    }
}
