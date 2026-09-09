//! Pure candle embedding models.

pub mod device;
pub mod error;
pub mod hub;

pub use candle_core::DType;
pub use candle_core::Device;
pub use error::CanddingError;
pub use error::Result;
