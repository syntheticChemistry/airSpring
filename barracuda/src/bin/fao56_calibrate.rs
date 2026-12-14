// SPDX-License-Identifier: AGPL-3.0-or-later
//! Cross-language Eq. 6 fixtures. Prints one JSON object.

use airspring_barracuda::eco::evapotranspiration::{
    fao56_penman_monteith_offset, format_milli, milli_from_f64, report_decimal,
    FAO56_PUBLISHED_KELVIN_OFFSET, PHYSICAL_KELVIN_OFFSET,
};
use serde_json::{json, Value};

fn main() {
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../control/fao56/calibration_fixtures.json"
    ))
    .expect("fixtures parse");
    let mut cases = Vec::new();
    for case in fixtures["cases"].as_array().expect("cases") {
        let rn = case["rn"].as_f64().expect("rn");
        let g = case["g"].as_f64().expect("g");
        let tmean = case["tmean_c"].as_f64().expect("tmean");
        let u2 = case["u2"].as_f64().expect("u2");
        let vpd = case["vpd"].as_f64().expect("vpd");
        let delta = case["delta"].as_f64().expect("delta");
        let gamma = case["gamma"].as_f64().expect("gamma");
        let mut offsets = Vec::new();
        for (name, offset) in [
            ("published_eq6_273", FAO56_PUBLISHED_KELVIN_OFFSET),
            ("physical_273_15", PHYSICAL_KELVIN_OFFSET),
        ] {
            let raw = fao56_penman_monteith_offset(rn, g, tmean, u2, vpd, delta, gamma, offset);
            let (milli, report, fault) = match milli_from_f64(raw) {
                Ok(milli) => (Some(milli), Some(format_milli(milli)), None),
                Err(fault) => (None, None, Some(fault)),
            };
            offsets.push(json!({
                "convention": name,
                "kelvin_offset": offset,
                "raw": raw,
                "milli": milli,
                "report": report,
                "fault": fault,
            }));
        }
        cases.push(json!({"id": case["id"], "offsets": offsets}));
    }
    let mut decimals = Vec::new();
    for item in fixtures["decimals"].as_array().expect("decimals") {
        let text = item.as_str().expect("decimal");
        match report_decimal(text) {
            Ok(report) => decimals.push(json!({"text": text, "report": report, "fault": null})),
            Err(fault) => decimals.push(json!({"text": text, "report": null, "fault": fault})),
        }
    }
    let mut edges = Vec::new();
    for item in fixtures["f64_edges"].as_array().expect("edges") {
        let (label, value) = if let Some(number) = item.as_f64() {
            (item.to_string(), number)
        } else if item.as_str() == Some("NaN") {
            ("NaN".to_string(), f64::NAN)
        } else if item.as_str() == Some("Infinity") {
            ("Infinity".to_string(), f64::INFINITY)
        } else {
            continue;
        };
        let result = milli_from_f64(value);
        edges.push(json!({
            "input": label,
            "milli": result.ok(),
            "fault": result.err(),
        }));
    }
    println!(
        "{}",
        json!({
            "arithmetic": "f64",
            "gpu_f64": "not_dispatched",
            "gpu_shader_eq6_offset": 273.0,
            "gpu_note": "barraCuda batched_elementwise_f64.wgsl uses T+273. WebGPU has no native f64. This run did not dispatch a device.",
            "cases": cases,
            "decimals": decimals,
            "f64_edges": edges,
        })
    );
}
