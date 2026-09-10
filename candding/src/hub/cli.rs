//! Shelling out to the `hf` cli.

use std::ffi::OsStr;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;

use crate::error::CanddingError;
use crate::error::Result;
use crate::hub::include_patterns;
use crate::registry::WeightsFormat;

/// `hf download <repo> --include ... [--revision r] [--quiet]`.
pub fn download_command(
  program: &OsStr,
  repo_id: &str,
  revision: Option<&str>,
  quiet: bool,
  format: WeightsFormat,
) -> Command {
  let mut cmd = Command::new(program);
  cmd.arg("download").arg(repo_id);
  for pattern in include_patterns(format) {
    cmd.arg("--include").arg(pattern);
  }
  if let Some(revision) = revision {
    cmd.arg("--revision").arg(revision);
  }
  if quiet {
    cmd.arg("--quiet");
  }
  cmd
}

/// Runs `hf download --quiet` and returns the snapshot directory it prints.
pub fn download(repo_id: &str, revision: Option<&str>, format: WeightsFormat) -> Result<PathBuf> {
  let hint = crate::hub::download_hint(repo_id, revision.unwrap_or("main"), format);
  run(
    download_command(OsStr::new("hf"), repo_id, revision, true, format),
    repo_id,
    hint,
  )
}

pub(crate) fn run(mut cmd: Command, repo_id: &str, hint: String) -> Result<PathBuf> {
  tracing::info!(repo_id, "downloading with the hf cli");
  let output = cmd.output().map_err(|e| match e.kind() {
    ErrorKind::NotFound => CanddingError::HfCliMissing { hint },
    _ => CanddingError::Io(e),
  })?;
  if !output.status.success() {
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if looks_gated(&stderr) {
      return Err(CanddingError::GatedModel {
        id: repo_id.to_string(),
      });
    }
    return Err(CanddingError::HfCliFailed {
      status: output.status.code().unwrap_or(-1),
      stderr,
    });
  }
  parse_snapshot_path(&String::from_utf8_lossy(&output.stdout)).ok_or_else(|| {
    CanddingError::HfCliFailed {
      status: 0,
      stderr: "hf printed no snapshot path".to_string(),
    }
  })
}

fn looks_gated(stderr: &str) -> bool {
  let lower = stderr.to_ascii_lowercase();
  stderr.contains("401 Client Error")
    || stderr.contains("403 Client Error")
    || stderr.contains("GatedRepoError")
    || lower.contains("gated")
    || lower.contains("restricted")
}

/// The last non-empty line of `--quiet` output is the snapshot path.
pub fn parse_snapshot_path(stdout: &str) -> Option<PathBuf> {
  stdout
    .lines()
    .map(str::trim)
    .rfind(|line| !line.is_empty())
    .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
  use std::fs;
  use std::sync::Mutex;

  use tempfile::tempdir;

  use super::*;

  /// Tests that write and execute a fake `hf` hold this lock: on Linux a fork in another test thread while
  /// the script is still open for writing makes the exec fail with `ETXTBSY`.
  static FAKE_HF: Mutex<()> = Mutex::new(());

  #[test]
  fn command_has_patterns_revision_and_quiet() {
    let cmd = download_command(
      OsStr::new("hf"),
      "org/model",
      Some("abc"),
      true,
      WeightsFormat::Safetensors,
    );
    let args: Vec<String> = cmd
      .get_args()
      .map(|a| a.to_string_lossy().into_owned())
      .collect();
    assert_eq!(args[0], "download");
    assert_eq!(args[1], "org/model");
    assert!(args.windows(2).any(|w| w == ["--include", "*.safetensors"]));
    assert!(args.windows(2).any(|w| w == ["--revision", "abc"]));
    assert_eq!(args.last().unwrap(), "--quiet");

    let pickle = download_command(
      OsStr::new("hf"),
      "org/model",
      None,
      true,
      WeightsFormat::Pickle,
    );
    let args: Vec<String> = pickle
      .get_args()
      .map(|a| a.to_string_lossy().into_owned())
      .collect();
    assert!(
      args
        .windows(2)
        .any(|w| w == ["--include", "pytorch_model.bin"])
    );
  }

  #[test]
  fn parses_last_line() {
    let out = "Warning: unauthenticated\n\n/cache/models--o--m/snapshots/abc\n";
    assert_eq!(
      parse_snapshot_path(out),
      Some(PathBuf::from("/cache/models--o--m/snapshots/abc"))
    );
    assert_eq!(parse_snapshot_path("\n  \n"), None);
  }

  #[cfg(unix)]
  fn fake_hf(dir: &std::path::Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join("hf");
    fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
  }

  #[cfg(unix)]
  #[test]
  fn run_returns_printed_path() {
    let _guard = FAKE_HF.lock().unwrap();
    let dir = tempdir().unwrap();
    let hf = fake_hf(dir.path(), "echo /snap/abc");
    let path = run(
      download_command(
        hf.as_os_str(),
        "o/m",
        None,
        true,
        WeightsFormat::Safetensors,
      ),
      "o/m",
      String::new(),
    )
    .unwrap();
    assert_eq!(path, PathBuf::from("/snap/abc"));
  }

  #[cfg(unix)]
  #[test]
  fn run_maps_gated_and_failures() {
    let _guard = FAKE_HF.lock().unwrap();
    let dir = tempdir().unwrap();
    let gated = fake_hf(
      dir.path(),
      "echo '403 Client Error: Forbidden for url: https://huggingface.co/o/m' >&2; exit 1",
    );
    assert!(matches!(
      run(
        download_command(
          gated.as_os_str(),
          "o/m",
          None,
          true,
          WeightsFormat::Safetensors
        ),
        "o/m",
        String::new(),
      )
      .unwrap_err(),
      CanddingError::GatedModel { .. }
    ));
    let broken = fake_hf(dir.path(), "echo boom >&2; exit 2");
    assert!(matches!(
      run(
        download_command(
          broken.as_os_str(),
          "o/m",
          None,
          true,
          WeightsFormat::Safetensors
        ),
        "o/m",
        String::new(),
      )
      .unwrap_err(),
      CanddingError::HfCliFailed { status: 2, .. }
    ));
    let not_gated = fake_hf(dir.path(), "echo '4013 bytes copied' >&2; exit 2");
    assert!(matches!(
      run(
        download_command(
          not_gated.as_os_str(),
          "o/m",
          None,
          true,
          WeightsFormat::Safetensors
        ),
        "o/m",
        String::new(),
      )
      .unwrap_err(),
      CanddingError::HfCliFailed { status: 2, .. }
    ));
  }

  #[test]
  fn missing_program_is_cli_missing() {
    let cmd = download_command(
      OsStr::new("/definitely/missing/hf"),
      "o/m",
      None,
      true,
      WeightsFormat::Safetensors,
    );
    assert!(matches!(
      run(
        cmd,
        "o/m",
        crate::hub::download_hint("o/m", "main", WeightsFormat::Safetensors)
      )
      .unwrap_err(),
      CanddingError::HfCliMissing { .. }
    ));
  }
}
