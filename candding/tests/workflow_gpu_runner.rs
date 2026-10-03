//! Only `cuda.yml`, on a manual dispatch or a `v*` tag, may start the paid `gpu-t4` runner.

use std::fs;
use std::path::PathBuf;

const RUNNER: &str = "gpu-t4";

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
fn cuda_yml_runs_only_on_dispatch_and_a_pushed_v_tag() {
  let (_, text) = workflows()
    .into_iter()
    .find(|(name, _)| name == "cuda.yml")
    .expect("cuda.yml");
  let top: Vec<&str> = text.lines().filter(|line| line.starts_with("on")).collect();
  assert_eq!(top, ["on:"], "cuda.yml has one `on:` block");
  let block: Vec<&str> = text
    .lines()
    .skip_while(|line| *line != "on:")
    .skip(1)
    .take_while(|line| line.is_empty() || line.starts_with(' '))
    .filter(|line| !line.trim().is_empty())
    .collect();
  let triggers: Vec<&str> = block
    .iter()
    .copied()
    .filter(|line| !line.starts_with("   "))
    .collect();
  assert_eq!(
    triggers,
    ["  workflow_dispatch:", "  push:"],
    "cuda.yml's `on:` may hold only workflow_dispatch and push"
  );
  let push_filters: Vec<&str> = block
    .iter()
    .copied()
    .skip_while(|line| *line != "  push:")
    .skip(1)
    .collect();
  assert_eq!(
    push_filters,
    ["    tags: ['v*']"],
    "cuda.yml's push is filtered to v* tags only"
  );
}

/// The paid full sweep runs only when a dispatch asks for it: a plain dispatch runs the CI set.
#[test]
fn cuda_yml_s_sweep_input_defaults_to_the_ci_set() {
  let (_, text) = workflows()
    .into_iter()
    .find(|(name, _)| name == "cuda.yml")
    .expect("cuda.yml");
  let sweep: Vec<&str> = text
    .lines()
    .skip_while(|line| *line != "      sweep:")
    .skip(1)
    .take_while(|line| line.starts_with("        "))
    .collect();
  assert!(sweep.contains(&"        default: ci"), "{sweep:?}");
}
