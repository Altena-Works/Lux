//! Dual-Stream Overlapped CPU->GPU KV Prefetcher (`giant/kv_quant_stream.py:AsyncKVPrefetcher`).
//!
//! Schedules next-layer CPU->GPU KV uploads on a dedicated CUDA `copy_stream` while the
//! `compute_stream` executes the current layer, synchronized strictly via `release_event` and
//! `ready_event` barriers with pinned host staging buffers for true PCIe DMA overlap.

use std::collections::BTreeMap;

use crate::driver::{
    CudaBuffer, CudaContext, CudaError, CudaEvent, CudaPinnedBuffer, CudaStream,
};

/// Prefetched GPU `(K, V)` pair ready for consumption on the compute stream.
pub struct PrefetchedKvBuffers {
    pub layer_id: usize,
    pub k: CudaBuffer<f32>,
    pub v: CudaBuffer<f32>,
}

struct PendingEntry {
    k_dev: CudaBuffer<f32>,
    v_dev: CudaBuffer<f32>,
    // Keep pinned host staging alive until copy_stream DMA finishes!
    _k_pinned: CudaPinnedBuffer<f32>,
    _v_pinned: CudaPinnedBuffer<f32>,
    ready_event: CudaEvent,
    _release_event: CudaEvent,
}

/// Dual-stream asynchronous CPU->GPU KV prefetcher matching `giant/kv_quant_stream.py`.
pub struct AsyncKVPrefetcher {
    ctx: CudaContext,
    compute_stream: CudaStream,
    copy_stream: CudaStream,
    pending: BTreeMap<usize, PendingEntry>,
    prefetches_issued: usize,
    prefetches_consumed: usize,
}

impl AsyncKVPrefetcher {
    /// Creates a dual-stream prefetcher with dedicated non-blocking compute & copy streams.
    pub fn new(ctx: &CudaContext) -> Result<Self, CudaError> {
        let compute_stream = ctx.create_stream()?;
        let copy_stream = ctx.create_stream()?;
        Ok(Self {
            ctx: ctx.clone(),
            compute_stream,
            copy_stream,
            pending: BTreeMap::new(),
            prefetches_issued: 0,
            prefetches_consumed: 0,
        })
    }

    /// Reference to the prefetcher's compute stream.
    pub fn compute_stream(&self) -> &CudaStream {
        &self.compute_stream
    }

    /// Reference to the prefetcher's dedicated DMA copy stream.
    pub fn copy_stream(&self) -> &CudaStream {
        &self.copy_stream
    }

    pub fn prefetches_issued(&self) -> usize {
        self.prefetches_issued
    }

    pub fn prefetches_consumed(&self) -> usize {
        self.prefetches_consumed
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Schedules asynchronous pinned-RAM -> GPU upload of `(k_host, v_host)` for `layer_id` on
    /// `copy_stream`, gated by a `release_event` recorded on `compute_stream`.
    pub fn enqueue(
        &mut self,
        layer_id: usize,
        k_host: &[f32],
        v_host: &[f32],
    ) -> Result<(), CudaError> {
        if k_host.len() != v_host.len() {
            return Err(CudaError::ShapeMismatch(
                "AsyncKVPrefetcher k_host and v_host lengths must match".into(),
            ));
        }

        // 1. Record release_event on compute_stream so copy_stream waits for prior compute use.
        let release_event = self.ctx.create_event(false)?;
        release_event.record(&self.compute_stream)?;
        self.copy_stream.wait_event(&release_event)?;

        // 2. Stage into page-locked pinned host memory and launch async DMA on copy_stream.
        let mut k_pinned = self.ctx.alloc_pinned::<f32>(k_host.len())?;
        let mut v_pinned = self.ctx.alloc_pinned::<f32>(v_host.len())?;
        k_pinned.copy_from_slice(k_host)?;
        v_pinned.copy_from_slice(v_host)?;

        let mut k_dev = self.ctx.alloc_zeros::<f32>(k_host.len())?;
        let mut v_dev = self.ctx.alloc_zeros::<f32>(v_host.len())?;
        k_dev.copy_from_pinned_async(&k_pinned, &self.copy_stream)?;
        v_dev.copy_from_pinned_async(&v_pinned, &self.copy_stream)?;

        // 3. Record ready_event on copy_stream so compute_stream can overlap until consume().
        let ready_event = self.ctx.create_event(false)?;
        ready_event.record(&self.copy_stream)?;

        self.prefetches_issued += 1;
        self.pending.insert(
            layer_id,
            PendingEntry {
                k_dev,
                v_dev,
                _k_pinned: k_pinned,
                _v_pinned: v_pinned,
                ready_event,
                _release_event: release_event,
            },
        );
        Ok(())
    }

    /// Waits on `ready_event` inside `compute_stream` (GPU-side wait, non-blocking to CPU!)
    /// and returns the uploaded `(K, V)` GPU buffers for `layer_id`.
    pub fn consume(&mut self, layer_id: usize) -> Result<Option<PrefetchedKvBuffers>, CudaError> {
        let Some(entry) = self.pending.remove(&layer_id) else {
            return Ok(None);
        };
        // Non-blocking stream wait on GPU: compute_stream waits for copy_stream's ready_event.
        self.compute_stream.wait_event(&entry.ready_event)?;
        // Ensure DMA from pinned staging completed before dropping `_k_pinned`/`_v_pinned`.
        entry.ready_event.synchronize()?;
        self.prefetches_consumed += 1;
        Ok(Some(PrefetchedKvBuffers {
            layer_id,
            k: entry.k_dev,
            v: entry.v_dev,
        }))
    }

    /// Drains all in-flight transfers cleanly (required on cancel, relayout, or shutdown).
    pub fn drain(&mut self) -> Result<(), CudaError> {
        self.copy_stream.synchronize()?;
        self.compute_stream.synchronize()?;
        self.pending.clear();
        Ok(())
    }
}
