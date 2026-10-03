/// Matches `CC-BY-NC-4.0` and `NAVER Non-Commercial (Splade-Code)` by convention, so a new licence following either is caught.
pub fn is_non_commercial(license: &str) -> bool {
  let lower = license.to_lowercase();
  lower.contains("non-commercial") || lower.contains("-nc-") || lower.ends_with("-nc")
}
