//! Linux's figure: `MemAvailable` from `/proc/meminfo`, the kernel's estimate of what can be allocated without swapping.

/// The kernel writes the line in kibibytes.
pub(super) fn mem_available(meminfo: &str) -> Option<u64> {
  let value = meminfo
    .lines()
    .find_map(|line| line.strip_prefix("MemAvailable:"))?;
  let kib: u64 = value.trim().strip_suffix("kB")?.trim().parse().ok()?;
  kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn mem_available_is_read_in_kibibytes() {
    let meminfo = "MemTotal:       16374836 kB\nMemFree:          480112 kB\nMemAvailable:   12035340 kB\nBuffers:          201376 kB\n";
    assert_eq!(mem_available(meminfo), Some(12_035_340 * 1024));
  }

  /// Kernels before 3.14 have no `MemAvailable` line; no figure means no limit rather than a guess.
  #[test]
  fn a_missing_or_malformed_line_gives_no_figure() {
    assert_eq!(mem_available("MemTotal:       16374836 kB\n"), None);
    assert_eq!(mem_available("MemAvailable:   lots kB\n"), None);
    assert_eq!(mem_available("MemAvailable:   12035340 MB\n"), None);
  }
}
