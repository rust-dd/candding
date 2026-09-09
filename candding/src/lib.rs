//! Pure candle embedding models.

pub mod device;
pub mod error;
pub mod hub;
pub mod loader;
pub mod pooling;

pub use candle_core::DType;
pub use candle_core::Device;
pub use error::CanddingError;
pub use error::Result;
pub use pooling::Pooling;
