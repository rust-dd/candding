use std::fs;

use sha2::Digest;
use sha2::Sha256;

use super::open;

#[test]
fn jpeg_signature_and_pixels_match_pillow() {
  // Pillow 12.1.1 saved the 19×13 RGB grid at quality 82 with 4:2:0 baseline or 4:2:2 progressive scans.
  // Its channels at (x,y) are (73x+97y+17xy, 61(x XOR y)+3x, 255 if 3 divides x+y else 0), modulo 256.
  let cases: [(&[u8], &str); 2] = [
    (
      include_bytes!("fixtures/baseline.jpg"),
      "9bc8834ad320cb6822263e5cfc66d80b4c224c1663eb2a52079a7da2cd9b5349",
    ),
    (
      include_bytes!("fixtures/progressive.jpg"),
      "95d2584659d6efa393542b62f7a5441aeddbf765edc0ee0a29c1d7343f75f78c",
    ),
  ];
  let dir = tempfile::tempdir().unwrap();
  let path = dir.path().join("photo.png");
  for (jpeg, expected) in cases {
    fs::write(&path, jpeg).unwrap();
    let rgb = open(&path).unwrap().into_rgb8();
    assert_eq!(rgb.dimensions(), (19, 13));
    let digest: String = Sha256::digest(rgb.as_raw())
      .iter()
      .map(|b| format!("{b:02x}"))
      .collect();
    assert_eq!(digest, expected);
  }
}

#[test]
fn unreadable_image_names_its_path() {
  let dir = tempfile::tempdir().unwrap();
  let path = dir.path().join("invalid.jpg");
  fs::write(&path, []).unwrap();
  assert!(open(&path).unwrap_err().to_string().contains("invalid.jpg"));
}
