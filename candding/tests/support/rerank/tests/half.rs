//! `half_precision_max_abs` with a device the reference could not run on: the figure is `null`, `absent` records
//! why, and the ceiling comes from the devices present. A fixture that cannot say which device ran, or why one did
//! not, fails to load and names itself.

use super::*;

/// `half_precision_max_abs` whose `float16` entry is `float16` and whose `bfloat16` entry has both figures.
fn with_float16(float16: &str) -> String {
  meta_json(Some(&format!(
    r#"{{"float16": {float16}, "bfloat16": {{"cpu": 0.5, "mps": 0.25}}}}"#
  )))
}

/// The CPU run could not be made, so its figure is `null` with the reason, and MPS alone sets the ceiling.
#[test]
fn a_cpu_figure_may_be_absent_with_the_reason_recorded() {
  let text = with_float16(r#"{"cpu": null, "mps": 0.25, "absent": {"cpu": "did not finish"}}"#);
  let meta = parse_rerank_meta(FIXTURE, &text);
  let float16 = &meta.half_precision_max_abs.float16;
  assert_eq!(float16.cpu, None);
  assert_eq!(float16.absent["cpu"], "did not finish");
  let ceiling = rerank_tolerance_for_dtype(&Device::Cpu, DType::F16, &meta).max_abs;
  assert_eq!(ceiling, HALF_PRECISION_FACTOR * 0.25);
}

/// A `null` with no reason, or with a blank one, is a figure the fixture cannot account for.
#[test]
fn a_null_figure_without_a_reason_fails_naming_the_fixture() {
  for float16 in [
    r#"{"cpu": null, "mps": 0.25}"#,
    r#"{"cpu": null, "mps": 0.25, "absent": {"cpu": "  "}}"#,
    r#"{"cpu": null, "mps": 0.25, "absent": {"mps": "not run"}}"#,
  ] {
    let text = with_float16(float16);
    let message = panic_message(|| parse_rerank_meta(FIXTURE, &text));
    assert!(message.contains(FIXTURE), "{message}");
    assert!(message.contains("no reason"), "{float16}: {message}");
  }
}

/// A reason for a device that has a figure contradicts the figure.
#[test]
fn a_reason_for_a_device_with_a_figure_fails_naming_the_fixture() {
  let text = with_float16(r#"{"cpu": 0.5, "mps": 0.25, "absent": {"cpu": "not run"}}"#);
  let message = panic_message(|| parse_rerank_meta(FIXTURE, &text));
  assert!(message.contains(FIXTURE), "{message}");
  assert!(message.contains("a figure and a reason"), "{message}");
}

/// A half dtype that ran on no device at all has nothing to derive its ceiling from, whatever reasons it gives.
#[test]
fn a_half_dtype_with_no_device_figure_fails_naming_the_fixture() {
  let text = with_float16(
    r#"{"cpu": null, "mps": null, "absent": {"cpu": "did not finish", "mps": "no MPS"}}"#,
  );
  let message = panic_message(|| parse_rerank_meta(FIXTURE, &text));
  assert!(message.contains(FIXTURE), "{message}");
  assert!(message.contains("no device has a figure"), "{message}");
}

/// `null` says the reference did not run there; a missing `cpu` key says nothing, so it must not read the same.
#[test]
fn a_meta_without_a_cpu_key_fails_rather_than_reading_as_absent() {
  let text = with_float16(r#"{"mps": 0.25, "absent": {"cpu": "did not finish"}}"#);
  let message = panic_message(|| parse_rerank_meta(FIXTURE, &text));
  assert!(message.contains(FIXTURE), "{message}");
  assert!(message.contains("missing field `cpu`"), "{message}");
}

/// `absent` names only the devices a figure can come from.
#[test]
fn an_absent_device_that_is_not_cpu_or_mps_fails_naming_the_fixture() {
  let text = with_float16(r#"{"cpu": 0.5, "mps": 0.25, "absent": {"cuda": "not run"}}"#);
  let message = panic_message(|| parse_rerank_meta(FIXTURE, &text));
  assert!(message.contains(FIXTURE), "{message}");
  assert!(message.contains("\"cuda\""), "{message}");
}
