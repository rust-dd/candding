//! `fetch` under `HF_HUB_OFFLINE=1` names the missing model and opens no connection to the endpoint it is given.

use std::io::ErrorKind;
use std::net::TcpListener;
use std::process::Command;

use tempfile::tempdir;

#[test]
fn offline_fetch_names_the_model_and_opens_no_connection() {
  let listener = TcpListener::bind("127.0.0.1:0").unwrap();
  listener.set_nonblocking(true).unwrap();
  let home = tempdir().unwrap();
  let output = Command::new(env!("CARGO_BIN_EXE_candding"))
    .args(["fetch", "candding-test/missing-model"])
    .env("HF_HUB_OFFLINE", "1")
    .env("HF_HOME", home.path())
    .env(
      "HF_ENDPOINT",
      format!("http://{}", listener.local_addr().unwrap()),
    )
    .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    .env_remove("HF_HUB_CACHE")
    .env_remove("HF_TOKEN")
    .output()
    .unwrap();
  let stderr = String::from_utf8_lossy(&output.stderr);
  assert!(!output.status.success(), "{stderr}");
  assert!(
    stderr.contains("candding-test/missing-model") && stderr.contains("HF_HUB_OFFLINE"),
    "{stderr}"
  );
  match listener.accept() {
    Err(error) => assert_eq!(error.kind(), ErrorKind::WouldBlock),
    Ok((_, peer)) => panic!("an offline fetch connected from {peer}"),
  }
}
