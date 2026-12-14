// SPDX-License-Identifier: AGPL-3.0-or-later
//! Browser entry for the airSpring FAO-56 composition.
//!
//! The equation stays in `airspring-barracuda`. This crate only crosses the
//! WASM boundary.

use airspring_barracuda::eco::evapotranspiration::{
    compose_fao56_json, fao56_penman_monteith_offset, format_milli, milli_from_f64,
};
use wasm_bindgen::prelude::wasm_bindgen;

/// Execute one FAO-56 request. The argument and the return value are JSON.
///
/// Arithmetic inside the composition is `f64`.
#[wasm_bindgen]
#[must_use]
pub fn fao56_execute(request_json: &str) -> String {
    compose_fao56_json(request_json)
}

/// Eq. 6 with an explicit kelvin offset. Same function as native Rust.
#[wasm_bindgen]
#[must_use]
pub fn fao56_equation(
    rn: f64,
    g: f64,
    tmean_c: f64,
    u2: f64,
    vpd_kpa: f64,
    delta: f64,
    gamma: f64,
    kelvin_offset: f64,
) -> f64 {
    fao56_penman_monteith_offset(rn, g, tmean_c, u2, vpd_kpa, delta, gamma, kelvin_offset)
}

/// Reporting field for one f64, or the fault name.
#[wasm_bindgen]
#[must_use]
pub fn fao56_report_milli(value: f64) -> String {
    match milli_from_f64(value) {
        Ok(milli) => format_milli(milli),
        Err(fault) => fault.to_string(),
    }
}
