//! Only `cuda.yml` may name the `gpu-t4` runner, and it may not run for a pull request: a pull request runs the
//! workflow files of its own merge ref, so either change would put code from outside on the GPU.

use std::fs;
use std::path::PathBuf;

const RUNNER: &str = "gpu-t4";

/// Every workflow file's name and its text without comment lines, in name order.
fn workflows() -> Vec<(String, String)> {
  let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.github/workflows");
  let mut files: Vec<(String, String)> = fs::read_dir(&dir)
    .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
    .map(|entry| {
      let path = entry.unwrap().path();
      let text = fs::read_to_string(&path).unwrap();
      let code: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect();
      let name = path.file_name().unwrap().to_string_lossy().into_owned();
      (name, code.join("\n"))
    })
    .collect();
  files.sort();
  files
}

#[test]
fn only_cuda_yml_names_the_gpu_runner() {
  let workflows = workflows();
  assert!(workflows.len() >= 5, "read {} workflows", workflows.len());
  for (name, text) in &workflows {
    assert_eq!(text.contains(RUNNER), name == "cuda.yml", "{name}");
  }
}

#[test]
fn cuda_yml_has_no_pull_request_trigger() {
  let (_, text) = workflows()
    .into_iter()
    .find(|(name, _)| name == "cuda.yml")
    .expect("cuda.yml");
  assert!(
    !text.contains("pull_request"),
    "cuda.yml may run only on workflow_dispatch and v* tags"
  );
}
