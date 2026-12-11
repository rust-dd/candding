use std::path::Path;
use std::path::PathBuf;

use ::image::DynamicImage;

/// One image in a batch. Paths and decoded images can be mixed in the same call.
#[derive(Clone, Copy)]
pub enum ImageSource<'a> {
  Path(&'a Path),
  Decoded(&'a DynamicImage),
}

impl<'a> From<&'a Path> for ImageSource<'a> {
  fn from(path: &'a Path) -> Self {
    Self::Path(path)
  }
}

impl<'a> From<&'a PathBuf> for ImageSource<'a> {
  fn from(path: &'a PathBuf) -> Self {
    Self::Path(path.as_path())
  }
}

impl<'a> From<&'a str> for ImageSource<'a> {
  fn from(path: &'a str) -> Self {
    Self::Path(Path::new(path))
  }
}

impl<'a> From<&'a String> for ImageSource<'a> {
  fn from(path: &'a String) -> Self {
    Self::from(path.as_str())
  }
}

impl<'a> From<&'a DynamicImage> for ImageSource<'a> {
  fn from(image: &'a DynamicImage) -> Self {
    Self::Decoded(image)
  }
}

// A slice borrows each element once more when the caller already has references.
macro_rules! borrowed_input {
  ($ty:ty) => {
    impl<'a> From<&&'a $ty> for ImageSource<'a> {
      fn from(value: &&'a $ty) -> Self {
        (*value).into()
      }
    }
  };
}

borrowed_input!(Path);
borrowed_input!(PathBuf);
borrowed_input!(str);
borrowed_input!(String);
borrowed_input!(DynamicImage);

impl<'a> From<&'a ImageSource<'_>> for ImageSource<'a> {
  fn from(source: &'a ImageSource<'_>) -> Self {
    *source
  }
}
