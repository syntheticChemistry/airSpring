// SPDX-License-Identifier: AGPL-3.0-or-later
//! FAO-56 composition: station observations to ET₀.
//!
//! Calls the existing atmosphere, radiation, and Penman–Monteith primitives.
//! Monthly soil heat uses Eq. 43. Daily steps leave G at zero inside this
//! composition. [`super::daily_et0`] is a different entry point and is not used
//! here, because it hard-codes G = 0.

use serde::{Deserialize, Serialize};

use super::atmosphere::{
    actual_vapour_pressure_rh, atmospheric_pressure, mean_saturation_vapour_pressure,
    psychrometric_constant, saturation_vapour_pressure, vapour_pressure_slope, wind_speed_at_2m,
};
use super::penman_monteith::{fao56_penman_monteith, fao56_penman_monteith_offset};
use super::report::{format_milli, milli_from_f64};
use super::radiation::{
    soil_heat_flux_monthly, solar_radiation_from_sunshine, solar_radiation_from_temperature,
};
use crate::eco::solar::{
    clear_sky_radiation, daylight_hours, extraterrestrial_radiation, net_longwave_radiation,
    net_radiation, net_shortwave_radiation,
};
use crate::error::AirSpringError;

/// Grass-reference albedo. FAO-56 Eq. 38.
const REFERENCE_ALBEDO: f64 = 0.23;
/// Interior Hargreaves coefficient when sunshine hours are absent. FAO-56 Eq. 50.
const DEFAULT_KRS: f64 = 0.16;

/// One station request. Field names are the shared human and agent contract.
///
/// Unknown keys are ignored so a benchmark row can be sent as-is.
#[derive(Debug, Clone, Deserialize)]
pub struct Fao56Request {
    /// Site label copied into the receipt. Empty when omitted.
    #[serde(default)]
    pub site: String,
    /// Daily maximum air temperature (°C).
    pub tmax_c: f64,
    /// Daily minimum air temperature (°C).
    pub tmin_c: f64,
    /// Latitude, degrees north.
    pub latitude_deg_n: f64,
    /// Station elevation (m).
    pub altitude_m: f64,
    /// Day of year, 1–366.
    pub day_of_year: u32,
    /// Actual sunshine hours. When set, Rs uses the Ångström formula.
    #[serde(default)]
    pub sunshine_hours: Option<f64>,
    /// Hargreaves kRs. Used only when sunshine hours are absent.
    #[serde(default)]
    pub krs: Option<f64>,
    /// Measured actual vapour pressure (kPa). Wins over humidity.
    #[serde(default)]
    pub ea_kpa: Option<f64>,
    /// Maximum relative humidity (%).
    #[serde(default)]
    pub rhmax_pct: Option<f64>,
    /// Minimum relative humidity (%).
    #[serde(default)]
    pub rhmin_pct: Option<f64>,
    /// Wind speed at 2 m (m/s). Also accepts `u2_m_s_estimated`.
    #[serde(default, alias = "u2_m_s_estimated")]
    pub u2_m_s: Option<f64>,
    /// Wind speed at 10 m (km/h). Converted to u₂ when `u2_m_s` is absent.
    #[serde(default)]
    pub wind_speed_10m_km_h: Option<f64>,
    /// Mean temperature of the current month (°C). Required for monthly G.
    #[serde(default)]
    pub t_month_c: Option<f64>,
    /// Mean temperature of the previous month (°C). Required for monthly G.
    #[serde(default)]
    pub t_month_prev_c: Option<f64>,
    /// Eq. 6 temperature offset. Absent keeps the historical airSpring value 273.15.
    /// Send 273.0 for the printed FAO-56 equation.
    #[serde(default)]
    pub kelvin_offset: Option<f64>,
}

/// Intermediates and ET₀ from one composition.
#[derive(Debug, Clone, Serialize)]
pub struct Fao56Receipt {
    /// Site label from the request.
    pub site: String,
    /// Primitive that produced ET₀.
    pub method: &'static str,
    /// Numeric type used by the composition.
    pub arithmetic: &'static str,
    /// How soil heat flux was obtained.
    pub soil_heat: &'static str,
    /// Mean air temperature (°C).
    pub tmean_c: f64,
    /// Wind at 2 m (m/s).
    pub u2_m_s: f64,
    /// Slope of the saturation curve (kPa/°C).
    pub delta_kpa_per_c: f64,
    /// Atmospheric pressure (kPa).
    pub pressure_kpa: f64,
    /// Psychrometric constant (kPa/°C).
    pub gamma_kpa_per_c: f64,
    /// Mean saturation vapour pressure (kPa).
    pub es_kpa: f64,
    /// Actual vapour pressure (kPa).
    pub ea_kpa: f64,
    /// Vapour-pressure deficit (kPa).
    pub vpd_kpa: f64,
    /// Extraterrestrial radiation (MJ/m²/day).
    pub ra_mj_m2_day: f64,
    /// Maximum daylight hours.
    pub daylight_hours: f64,
    /// Solar radiation (MJ/m²/day).
    pub rs_mj_m2_day: f64,
    /// Clear-sky solar radiation (MJ/m²/day).
    pub rso_mj_m2_day: f64,
    /// Net shortwave radiation (MJ/m²/day).
    pub rns_mj_m2_day: f64,
    /// Net longwave radiation (MJ/m²/day).
    pub rnl_mj_m2_day: f64,
    /// Net radiation (MJ/m²/day).
    pub rn_mj_m2_day: f64,
    /// Soil heat flux (MJ/m²/day).
    #[serde(rename = "G_mj_m2_day")]
    pub g_mj_m2_day: f64,
    /// Reference evapotranspiration (mm/day). Unrounded.
    pub et0_mm_day: f64,
    /// Offset added to Celsius in Eq. 6.
    pub kelvin_offset: f64,
    /// Which Eq. 6 convention produced `et0_mm_day`.
    pub kelvin_convention: &'static str,
    /// Thousandths of a millimetre per day, half away from zero. Absent when the value is not finite.
    pub et0_milli: Option<i64>,
    /// Reporting field `000.000`. Absent when rounding fails.
    pub et0_report: Option<String>,
}

/// Compose one FAO-56 ET₀ from station observations.
///
/// # Errors
///
/// Returns [`AirSpringError::InvalidInput`] when wind is missing, daylight
/// hours are not positive, or the request cannot be evaluated.
pub fn compose_fao56(req: &Fao56Request) -> Result<Fao56Receipt, AirSpringError> {
    let tmean = f64::midpoint(req.tmax_c, req.tmin_c);
    let u2 = resolve_wind(req)?;
    let latitude_rad = req.latitude_deg_n.to_radians();
    let delta = vapour_pressure_slope(tmean);
    let pressure = atmospheric_pressure(req.altitude_m);
    let gamma = psychrometric_constant(pressure);
    let es = mean_saturation_vapour_pressure(req.tmin_c, req.tmax_c);
    let ea = resolve_ea(req);
    let vpd = es - ea;

    let ra = extraterrestrial_radiation(latitude_rad, req.day_of_year);
    let daylight = daylight_hours(latitude_rad, req.day_of_year);
    let rs = resolve_rs(req, daylight, ra)?;
    let rso = clear_sky_radiation(req.altitude_m, ra);
    let rns = net_shortwave_radiation(rs, REFERENCE_ALBEDO);
    let rnl = net_longwave_radiation(req.tmin_c, req.tmax_c, ea, rs, rso);
    let rn = net_radiation(rns, rnl);
    let (g, soil_heat) = resolve_soil_heat(req);
    let (et0, kelvin_offset, kelvin_convention) = match req.kelvin_offset {
        Some(offset) if offset.is_finite() => {
            let convention = if offset == 273.0 {
                "published_eq6_273"
            } else if offset == 273.15 {
                "physical_273_15"
            } else {
                "explicit"
            };
            (
                fao56_penman_monteith_offset(rn, g, tmean, u2, vpd, delta, gamma, offset),
                offset,
                convention,
            )
        }
        Some(_) => {
            return Err(AirSpringError::InvalidInput(
                "kelvin_offset must be finite".to_string(),
            ));
        }
        None => (
            fao56_penman_monteith(rn, g, tmean, u2, vpd, delta, gamma),
            273.15,
            "historical_airspring_273_15",
        ),
    };
    let et0_milli = milli_from_f64(et0).ok();
    let et0_report = et0_milli.map(format_milli);

    Ok(Fao56Receipt {
        site: req.site.clone(),
        method: "fao56_penman_monteith",
        arithmetic: "f64",
        soil_heat,
        tmean_c: tmean,
        u2_m_s: u2,
        delta_kpa_per_c: delta,
        pressure_kpa: pressure,
        gamma_kpa_per_c: gamma,
        es_kpa: es,
        ea_kpa: ea,
        vpd_kpa: vpd,
        ra_mj_m2_day: ra,
        daylight_hours: daylight,
        rs_mj_m2_day: rs,
        rso_mj_m2_day: rso,
        rns_mj_m2_day: rns,
        rnl_mj_m2_day: rnl,
        rn_mj_m2_day: rn,
        g_mj_m2_day: g,
        et0_mm_day: et0,
        kelvin_offset,
        kelvin_convention,
        et0_milli,
        et0_report,
    })
}

/// Parse a request JSON object and return a receipt JSON object.
///
/// Failures are a JSON object `{"error": "..."}` so a WASM caller can show
/// the message without a second error channel.
#[must_use]
pub fn compose_fao56_json(request_json: &str) -> String {
    let req = match serde_json::from_str::<Fao56Request>(request_json) {
        Ok(req) => req,
        Err(err) => return error_json(&err.to_string()),
    };
    match compose_fao56(&req) {
        Ok(receipt) => {
            serde_json::to_string(&receipt).unwrap_or_else(|err| error_json(&err.to_string()))
        }
        Err(err) => error_json(&err.to_string()),
    }
}

fn resolve_wind(req: &Fao56Request) -> Result<f64, AirSpringError> {
    if let Some(u2) = req.u2_m_s {
        return Ok(u2);
    }
    if let Some(km_h) = req.wind_speed_10m_km_h {
        return wind_speed_at_2m(km_h / 3.6, 10.0);
    }
    Err(AirSpringError::InvalidInput(
        "wind required: u2_m_s or wind_speed_10m_km_h".into(),
    ))
}

fn resolve_ea(req: &Fao56Request) -> f64 {
    if let Some(ea) = req.ea_kpa {
        return ea;
    }
    if let (Some(rh_max), Some(rh_min)) = (req.rhmax_pct, req.rhmin_pct) {
        return actual_vapour_pressure_rh(req.tmin_c, req.tmax_c, rh_min, rh_max);
    }
    saturation_vapour_pressure(req.tmin_c)
}

fn resolve_rs(req: &Fao56Request, daylight: f64, ra: f64) -> Result<f64, AirSpringError> {
    if let Some(sunshine) = req.sunshine_hours {
        return solar_radiation_from_sunshine(sunshine, daylight, ra);
    }
    let krs = req.krs.unwrap_or(DEFAULT_KRS);
    Ok(solar_radiation_from_temperature(
        req.tmax_c, req.tmin_c, ra, krs,
    ))
}

fn resolve_soil_heat(req: &Fao56Request) -> (f64, &'static str) {
    match (req.t_month_c, req.t_month_prev_c) {
        (Some(month), Some(previous)) => {
            (soil_heat_flux_monthly(month, previous), "monthly_eq43")
        }
        _ => (0.0, "daily_zero"),
    }
}

fn error_json(message: &str) -> String {
    serde_json::json!({ "error": message }).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[expect(clippy::expect_used, reason = "committed benchmark fixture")]
    fn bench() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../../../../control/fao56/benchmark_fao56.json"
        ))
        .expect("committed benchmark JSON")
    }

    #[expect(clippy::expect_used, reason = "committed benchmark fixture")]
    fn run_example(key: &str) -> (Fao56Receipt, serde_json::Value) {
        let bench = bench();
        let example = bench.get(key).expect("example").clone();
        let mut inputs = example.get("inputs").expect("inputs").clone();
        if let Some(obj) = inputs.as_object_mut() {
            obj.insert(
                "site".into(),
                serde_json::Value::String(key.to_owned()),
            );
        }
        let req: Fao56Request = serde_json::from_value(inputs).expect("request");
        let receipt = compose_fao56(&req).expect("composition");
        (receipt, example)
    }

    fn near(got: f64, expected: f64, tol: f64, label: &str) {
        let diff = (got - expected).abs();
        assert!(
            diff <= tol,
            "{label}: got {got} expected {expected} tol {tol} diff {diff}"
        );
    }

    #[test]
    #[expect(clippy::unwrap_used, reason = "committed benchmark fixture")]
    #[expect(clippy::expect_used, reason = "committed benchmark fixture")]
    fn committed_examples_match_printed_precision() {
        let (bangkok, b_ex) = run_example("example_17_bangkok_monthly");
        assert_eq!(bangkok.soil_heat, "monthly_eq43");
        near(bangkok.g_mj_m2_day, 0.14, 1e-9, "Bangkok G");
        near(
            bangkok.et0_mm_day,
            b_ex["expected_et0_mm_day"].as_f64().unwrap(),
            b_ex["tolerance_mm_day"].as_f64().unwrap(),
            "Bangkok ET0",
        );

        let (uccle, u_ex) = run_example("example_18_uccle_daily");
        assert_eq!(uccle.soil_heat, "daily_zero");
        near(uccle.g_mj_m2_day, 0.0, 1e-12, "Uccle G");
        near(
            uccle.et0_mm_day,
            u_ex["expected_et0_mm_day"].as_f64().unwrap(),
            u_ex["tolerance_mm_day"].as_f64().unwrap(),
            "Uccle ET0",
        );

        let (lyon, l_ex) = run_example("example_20_lyon_missing_data");
        assert_eq!(lyon.soil_heat, "daily_zero");
        near(
            lyon.et0_mm_day,
            l_ex["expected_et0_mm_day"].as_f64().unwrap(),
            l_ex["tolerance_mm_day"].as_f64().unwrap(),
            "Lyon ET0",
        );
    }

    #[test]
    #[expect(clippy::unwrap_used, reason = "committed benchmark fixture")]
    #[expect(clippy::expect_used, reason = "committed benchmark fixture")]
    fn changing_sunshine_and_wind_changes_bangkok() {
        let (baseline, _) = run_example("example_17_bangkok_monthly");
        let bench = bench();
        let mut inputs = bench["example_17_bangkok_monthly"]["inputs"].clone();
        let obj = inputs.as_object_mut().unwrap();
        obj.insert("sunshine_hours".into(), serde_json::json!(4.0));
        obj.insert("u2_m_s".into(), serde_json::json!(1.0));
        let req: Fao56Request = serde_json::from_value(inputs).unwrap();
        let changed = compose_fao56(&req).unwrap();
        assert!(
            (changed.et0_mm_day - baseline.et0_mm_day).abs() > 0.2,
            "changed {} baseline {}",
            changed.et0_mm_day,
            baseline.et0_mm_day
        );
        assert!(changed.rs_mj_m2_day < baseline.rs_mj_m2_day);
    }
}
