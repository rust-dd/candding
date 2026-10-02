//! The cache root `HubConfig::from_env` reads, checked in a child process so the variables stay out of this one.

use std::env;
use std::process::Command;

use candding::hub::cache;

const CHILD: &str = "CANDDING_CACHE_ROOT_CHILD";

/// The cache root a child process finds with `vars` set and every other cache variable removed.
fn root_with(vars: &[(&str, &str)]) -> String {
  let mut command = Command::new(env::current_exe().unwrap());
  command
    .args([
      "child_prints_the_cache_root",
      "--exact",
      "--ignored",
      "--nocapture",
    ])
    .env(CHILD, "1");
  for name in [
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_HOME",
    "XDG_CACHE_HOME",
  ] {
    command.env_remove(name);
  }
  command.env("HOME", "/home/u");
  command.envs(vars.iter().copied());
  let output = command.output().unwrap();
  let stdout = String::from_utf8_lossy(&output.stdout);
  assert!(output.status.success(), "{stdout}");
  let line = stdout
    .lines()
    .find_map(|line| line.strip_prefix("cache root: "));
  line.expect("the child printed no root").to_string()
}

#[test]
fn the_cache_root_takes_huggingface_hub_s_order() {
  assert_eq!(
    root_with(&[("XDG_CACHE_HOME", "/xdg")]),
    "/xdg/huggingface/hub"
  );
  assert_eq!(
    root_with(&[("XDG_CACHE_HOME", "/xdg"), ("HF_HOME", "/hf")]),
    "/hf/hub"
  );
  assert_eq!(
    root_with(&[("HF_HOME", "/hf"), ("HF_HUB_CACHE", "/hub")]),
    "/hub"
  );
  assert_eq!(
    root_with(&[("HF_HOME", "/hf"), ("HUGGINGFACE_HUB_CACHE", "/legacy/hub")]),
    "/legacy/hub"
  );
}

#[test]
fn the_cache_root_expands_a_tilde_and_a_variable() {
  assert_eq!(root_with(&[("HF_HOME", "~/hfhome")]), "/home/u/hfhome/hub");
  assert_eq!(
    root_with(&[("HF_HUB_CACHE", "$HOME/hubcache")]),
    "/home/u/hubcache"
  );
}

#[test]
#[ignore = "run in a child process by the tests above"]
fn child_prints_the_cache_root() {
  if env::var_os(CHILD).is_some() {
    println!("cache root: {}", cache::cache_dir().display());
  }
}
