//! sparkplug-cuda: the CUDA backend behind the 29-function C interface of
//! `include/sparkplug_cuda.h` (ARCHITECTURE.md §5).
//!
//! The `cuda` feature is opt-in. Without it (the M0 default) the crate still compiles the header
//! and checks every struct layout and constant against `sparkplug-core::backend` at build time,
//! and [`CudaBackend::new`] reports `Unsupported`, which the CLI maps to exit code 4.
use sparkplug_core::backend::SpkDeviceInfo;
use sparkplug_core::error::BackendError;

pub mod abi;
#[cfg(feature = "cuda")]
mod device;
#[cfg(feature = "cuda")]
pub mod ffi;

/// Whether this build links the CUDA kernels.
pub const fn compiled_with_cuda() -> bool {
    cfg!(feature = "cuda")
}

/// The CUDA backend: one context, one stream, graphs captured from launcher calls.
pub struct CudaBackend {
    #[cfg(feature = "cuda")]
    inner: device::Device,
    #[cfg(not(feature = "cuda"))]
    _never: std::convert::Infallible,
}

impl CudaBackend {
    /// Creates a context on device 0.
    pub fn new() -> Result<CudaBackend, BackendError> {
        #[cfg(feature = "cuda")]
        {
            Ok(CudaBackend { inner: device::Device::create()? })
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(unsupported())
        }
    }

    /// Reads the device attributes without creating a context (`spk_rt_probe`).
    pub fn probe() -> Result<SpkDeviceInfo, BackendError> {
        #[cfg(feature = "cuda")]
        {
            device::probe()
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(unsupported())
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn unsupported() -> BackendError {
    BackendError::Unsupported("sparkplug was built without the `cuda` feature; rebuild with `--features cuda` (M1) or use the reference backend".into())
}

#[cfg(feature = "cuda")]
impl sparkplug_core::backend::Backend for CudaBackend {
    fn caps(&self) -> &sparkplug_core::backend::DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: sparkplug_core::backend::MemClass) -> Result<sparkplug_core::backend::Buf, BackendError> {
        self.inner.alloc(bytes, class)
    }
    fn free(&mut self, buf: sparkplug_core::backend::Buf) {
        self.inner.free(buf)
    }
    fn adopt(&mut self, region: sparkplug_core::weights::HostRegion, read_only: bool) -> Result<sparkplug_core::backend::Dev, BackendError> {
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: sparkplug_core::backend::BufSlice, src: sparkplug_core::backend::BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn launch(&mut self, call: &sparkplug_core::backend::KernelCall<'_>) -> Result<(), BackendError> {
        self.inner.launch(call)
    }
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        self.inner.begin_graph()
    }
    fn end_graph(&mut self) -> Result<sparkplug_core::backend::GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn run_graph(&mut self, g: sparkplug_core::backend::GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: sparkplug_core::backend::Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: sparkplug_core::backend::Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
}

#[cfg(all(test, not(feature = "cuda")))]
mod tests {
    use super::*;

    #[test]
    fn without_the_feature_the_backend_is_unsupported() {
        assert!(!compiled_with_cuda());
        assert!(matches!(CudaBackend::new(), Err(BackendError::Unsupported(_))));
        assert!(matches!(CudaBackend::probe(), Err(BackendError::Unsupported(_))));
    }
}
