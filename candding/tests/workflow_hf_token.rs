//! The Hugging Face token reaches one step of one workflow, the full sweep's model fetch, and no line expands it.

use std::fs;
use std::path::PathBuf;

const SECRET: &str = "secrets.HF_TOKEN";

fn workflows() -> Vec<(String, String)> {
  let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.github/workflows");
  let mut files: Vec<(String, String)> = fs::read_dir(&dir)
    .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
    .map(|entry| {
      let path = entry.unwrap().path();
      let name = path.file_name().unwrap().to_string_lossy().into_owned();
      (name, fs::read_to_string(&path).unwrap())
    })
    .collect();
  files.sort();
  files
}

#[test]
fn only_the_full_sweep_s_fetch_step_is_given_the_hugging_face_token() {
  let mut given = Vec::new();
  for (name, text) in workflows() {
    let lines: Vec<&str> = text.lines().collect();
    for (index, line) in lines.iter().enumerate() {
      if line.trim_start().starts_with('#') {
        continue;
      }
      assert!(
        !line.contains("$HF_TOKEN") && !line.contains("${HF_TOKEN"),
        "{name} expands the token: {line}"
      );
      if line.contains(SECRET) {
        let step = lines[..index]
          .iter()
          .rev()
          .find(|line| line.starts_with("      - "))
          .map_or("", |step| step.trim());
        given.push((name.clone(), step.to_string(), line.trim().to_string()));
      }
    }
  }
  assert_eq!(
    given,
    [(
      "cuda.yml".to_string(),
      "- name: Fetch the full sweep's models".to_string(),
      "HF_TOKEN: ${{ secrets.HF_TOKEN }}".to_string()
    )]
  );
}
