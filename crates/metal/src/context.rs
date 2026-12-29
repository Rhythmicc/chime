//! Apple Metal device, embedded `tensa-ops` + `chime_custom` libraries, pre-compiled
//! [`SharedInferOps`] dispatcher, and single-encoder [`CommandBatch`] recorder backed by
//! `tensa-metal` (`clade:RFC-66`, `clade:DES-509`).

use std::{
    fmt,
    sync::{Arc, OnceLock},
};

use tensa_core::{Backend, CommandList, KernelEncoder, KernelLibrary};
use tensa_metal::{
    CommandBatch as TensaBatch, ComputePipeline as TensaPipeline, MetalContext as TensaCtx,
    MetalLibrary as TensaLibrary,
};
use tensa_ops::{ActivationDType, SharedInferOps, SharedOpsLibrary, TENSA_OPS_METALLIB};

use crate::{
    buffer::{BufferView, MetalBuffer, ScratchArena, StorageMode},
    error::Result,
};

include!(concat!(env!("OUT_DIR"), "/chime_custom_metallib.rs"));

/// Cached compute pipeline handle backed by [`tensa_metal::ComputePipeline`].
pub struct ComputePipeline {
    inner: TensaPipeline,
}

impl fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComputePipeline")
            .field("max_threads_per_tg", &self.inner.max_threads_per_tg())
            .finish_non_exhaustive()
    }
}

/// Top-level native Metal context backed by [`tensa_metal::MetalContext`], owning pre-compiled
/// FP16 `tensa-ops` inference dispatchers plus Chime's product-specific custom library
/// (`snlm_gather_q8`, `concat_pair_f16`).
pub struct MetalContext {
    inner: Arc<TensaCtx>,
    ops_lib: SharedOpsLibrary,
    custom_lib: TensaLibrary,
    infer_ops: SharedInferOps<TensaCtx>,
}

impl fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalContext")
            .field("device_name", &self.inner.device_name())
            .field("tier", &self.ops_lib.tier())
            .field("aot_metallib_kb", &(Self::aot_metallib_bytes() / 1024))
            .finish_non_exhaustive()
    }
}

impl MetalContext {
    /// Returns `true` when a Metal GPU device is available on this host (false on headless CI VMs
    /// without a virtual GPU).
    #[must_use]
    pub fn is_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| TensaCtx::new().is_ok())
    }

    /// Initializes the Apple Silicon GPU device, loads the trimmed `tensa-ops` (`infer-f16`)
    /// library and Chime's custom library, and pre-compiles all FP16 inference compute pipelines.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if no Metal GPU exists or shader/pipeline compilation fails.
    pub fn new() -> Result<Self> {
        let inner = Arc::new(TensaCtx::new()?);
        let ops_lib = SharedOpsLibrary::load(Arc::clone(&inner))?;
        let custom_lib = inner.load_tiered_library(&CHIME_CUSTOM_METALLIB)?;
        let infer_ops = SharedInferOps::from_library(ops_lib.library(), ActivationDType::F16)?;
        Ok(Self {
            inner,
            ops_lib,
            custom_lib,
            infer_ops,
        })
    }

    /// Underlying `tensa-metal` backend context.
    #[must_use]
    pub(crate) fn tensa_device(&self) -> &TensaCtx {
        self.inner.as_ref()
    }

    /// Pre-compiled generic FP16 inference compute dispatcher (`tensa-ops`).
    #[must_use]
    pub(crate) const fn infer_ops(&self) -> &SharedInferOps<TensaCtx> {
        &self.infer_ops
    }

    /// Returns the Apple GPU device name (e.g., `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.inner.device_name()
    }

    /// Returns the active Apple Metal capability tier selected for `tensa-ops`
    /// (`metal2`, `metal3`, `metal4`, or `metal4.1`).
    #[must_use]
    pub const fn metal_tier(&self) -> tensa_core::MetalTier {
        self.ops_lib.tier()
    }

    /// Returns the human-readable backend tier label (e.g., `"metal4.1"`, `"metal4"`, `"metal3"`).
    #[must_use]
    pub const fn metal_tier_label(&self) -> &'static str {
        self.ops_lib.tier().as_str()
    }

    /// Size in bytes of the embedded portable Metal 3 AOT libraries (`tensa-ops` +
    /// `chime_custom`).
    #[must_use]
    pub const fn aot_metallib_bytes() -> usize {
        TENSA_OPS_METALLIB.metal3.len() + CHIME_CUSTOM_METALLIB.metal3.len()
    }

    /// Allocates a [`MetalBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Allocation`] on failure.
    pub fn alloc_buffer(&self, len_bytes: usize, mode: StorageMode) -> Result<MetalBuffer> {
        MetalBuffer::alloc(self.inner.as_ref(), len_bytes, mode)
    }

    /// Allocates a shared buffer initialized from raw bytes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Allocation`] on failure.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<MetalBuffer> {
        MetalBuffer::from_bytes(self.inner.as_ref(), bytes)
    }

    /// Allocates a static `Private` [`ScratchArena`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Allocation`] on failure.
    pub fn alloc_arena(&self, capacity_bytes: usize) -> Result<ScratchArena> {
        ScratchArena::new(self.inner.as_ref(), capacity_bytes)
    }

    /// Loads (or fetches cached) compute pipeline `name` from Chime's custom AOT library first,
    /// falling back to `tensa-ops` (`TENSA_OPS_METALLIB`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Pipeline`] if `name` is missing from both libraries.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        if self.custom_lib.has_function(name) {
            return Ok(ComputePipeline {
                inner: self.custom_lib.kernel(name)?,
            });
        }
        Ok(ComputePipeline {
            inner: self.ops_lib.library().kernel(name)?,
        })
    }

    /// Begins a single-encoder [`CommandBatch`] on this context's command queue.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError`] if Metal cannot create a command buffer/encoder.
    pub fn begin_batch(&self) -> Result<CommandBatch> {
        Ok(CommandBatch {
            inner: self.inner.begin_batch()?,
        })
    }
}

/// One Metal command buffer + single open compute encoder recording an entire forward pass with
/// zero intermediate CPU/GPU sync barriers.
pub struct CommandBatch {
    inner: TensaBatch,
}

impl fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandBatch").finish_non_exhaustive()
    }
}

impl CommandBatch {
    /// Exposes the underlying `tensa-metal` encoder for zero-overhead `tensa-ops` dispatches.
    #[inline]
    pub(crate) const fn encoder(&mut self) -> &mut TensaBatch {
        &mut self.inner
    }

    /// Binds the active compute pipeline.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Execution`] if already committed.
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) -> Result<()> {
        self.inner.set_kernel(&pipeline.inner)?;
        Ok(())
    }

    /// Binds a bounds-checked [`BufferView`] at shader buffer slot `index`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Execution`] if already committed.
    pub fn set_buffer(&mut self, index: usize, view: BufferView<'_>) -> Result<()> {
        self.inner.set_buffer(index, view.into_tensa())?;
        Ok(())
    }

    /// Copies a small `Copy` uniform struct (`<= 4 KiB`) inline into the command stream.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::InvalidArgs`] if `size_of::<T>() > 4096`.
    pub fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        self.inner.set_bytes(index, value)?;
        Ok(())
    }

    /// Dispatches a non-uniform thread grid.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Execution`] if already committed.
    pub fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        self.inner.dispatch_threads(grid, tg)?;
        Ok(())
    }

    /// Dispatches `tgs` threadgroups of size `tg`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Execution`] if already committed.
    pub fn dispatch_threadgroups(
        &mut self,
        tgs: (usize, usize, usize),
        tg: (usize, usize, usize),
    ) -> Result<()> {
        self.inner.dispatch_threadgroups(tgs, tg)?;
        Ok(())
    }

    /// Ends the compute encoder, commits the command buffer, and waits for GPU completion.
    ///
    /// # Errors
    ///
    /// Returns [`crate::MetalError::Execution`] if Metal reports a GPU execution error.
    pub fn commit_and_wait(self) -> Result<()> {
        self.inner.commit_and_wait()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;

    #[test]
    fn aot_metallib_embedded_and_pipeline_lookup_works() {
        assert!(MetalContext::aot_metallib_bytes() > 0);
        if !MetalContext::is_available() {
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");
        assert!(!ctx.device_name().is_empty());

        assert!(ctx.pipeline("snlm_gather_q8").is_ok());
        assert!(ctx.pipeline("concat_pair_f16").is_ok());
        assert!(ctx.pipeline("infer_rms_norm_f16").is_ok());
        assert!(ctx.pipeline("nonexistent_chime_kernel_xyz").is_err());
    }

    #[test]
    fn command_batch_copy_f16_roundtrip_and_inline_limit() {
        if !MetalContext::is_available() {
            return;
        }
        let ctx = MetalContext::new().expect("MetalContext::new");

        let input: Vec<f16> = [0.0f32, 1.5, -2.25, 3.75, 42.0, -0.5, 8.0, 16.0]
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let mut src = ctx
            .alloc_buffer(input.len() * 2, StorageMode::Shared)
            .expect("src buf");
        src.write_slice(&input).expect("write src");
        let dst = ctx
            .alloc_buffer(input.len() * 2, StorageMode::Shared)
            .expect("dst buf");

        let mut batch = ctx.begin_batch().expect("begin_batch");
        let oversized = [0u8; 4097];
        assert!(batch.set_bytes(0, &oversized).is_err());

        let count = u32::try_from(input.len()).expect("len fits u32");
        ctx.infer_ops()
            .copy(
                batch.encoder(),
                src.view().into_tensa(),
                dst.view().into_tensa(),
                count,
            )
            .expect("infer_ops.copy");
        batch.commit_and_wait().expect("commit_and_wait");

        let out: Vec<f16> = dst.read_vec(input.len()).expect("read dst");
        assert_eq!(out, input);
    }
}
