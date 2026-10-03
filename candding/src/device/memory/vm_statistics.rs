//! macOS's figure: the free, inactive, speculative and purgeable pages `vm_stat` reports.

use std::sync::OnceLock;

unsafe extern "C" {
  // Declared here because libc deprecates its own binding.
  fn mach_host_self() -> libc::mach_port_t;
}

/// Each `mach_host_self` call adds a reference to the port, so it is taken once.
static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();

pub(super) fn available_bytes() -> Option<u64> {
  let host = *HOST.get_or_init(|| unsafe { mach_host_self() });
  let mut stats = unsafe { std::mem::zeroed::<libc::vm_statistics64>() };
  let mut count = libc::HOST_VM_INFO64_COUNT;
  let status = unsafe {
    libc::host_statistics64(
      host,
      libc::HOST_VM_INFO64,
      (&raw mut stats).cast(),
      &mut count,
    )
  };
  if status != libc::KERN_SUCCESS {
    return None;
  }
  // `free_count` already holds the speculative pages `vm_stat` lists apart.
  let pages = u64::from(stats.free_count)
    + u64::from(stats.inactive_count)
    + u64::from(stats.purgeable_count);
  let page_size = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
  pages.checked_mul(page_size)
}

#[cfg(test)]
mod tests {
  use std::process::Command;

  /// `vm_stat`'s own four counts, the figure the project's memory scripts read.
  fn vm_stat_bytes() -> u64 {
    let output = Command::new("vm_stat").output().unwrap();
    let text = String::from_utf8(output.stdout).unwrap();
    let page: u64 = text
      .split("page size of ")
      .nth(1)
      .and_then(|rest| rest.split_whitespace().next())
      .unwrap()
      .parse()
      .unwrap();
    let pages = |label: &str| -> u64 {
      let line = text
        .lines()
        .find_map(|line| line.strip_prefix(label))
        .unwrap();
      line.trim().trim_end_matches('.').parse().unwrap()
    };
    let total = [
      "Pages free:",
      "Pages inactive:",
      "Pages speculative:",
      "Pages purgeable:",
    ]
    .into_iter()
    .map(pages)
    .sum::<u64>();
    total * page
  }

  /// Pages move between the counts while the test runs, so the figure is held to the readings around it.
  #[test]
  fn the_figure_matches_vm_stat() {
    let before = vm_stat_bytes();
    let figure = super::available_bytes().unwrap();
    let after = vm_stat_bytes();
    let (low, high) = (before.min(after) as f64, before.max(after) as f64);
    let figure_f = figure as f64;
    assert!(
      figure_f >= low * 0.9 && figure_f <= high * 1.1,
      "{low} <= {figure} <= {high}"
    );
  }
}
