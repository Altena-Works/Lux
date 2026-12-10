//! Lux v1.0 CUDA GPU Backend (`lux-cuda`) — Milestone R8.
//!
//! Zero external crates: dynamically loads `nvcuda.dll` (Windows) / `libcuda.so.1` (Unix) via
//! direct FFI isolated strictly inside [`driver`], and JIT-loads `compute_80` PTX compiled from
//! `kernels/lux_kernels.cu` by `build.rs`.
//!
//! Modules:
//! - [`driver`]: Safe RAII wrappers (`CudaDevice`, `CudaContext`, `CudaStream`, `CudaEvent`,
//!   `CudaBuffer<T>`, `CudaPinnedBuffer<T>`, `CudaModule`, `CudaFunction`, `CudaGraph`, `CudaGraphExec`).
//! - [`kernels`]: Typed launchers for all Lux PTX kernels (`gqa_folded_attention_f32`,
//!   `photon_semigroup_cumulant_attn_f32`, `aabb_upper_bound_score_f32`, `k8v4_quantize_f32`,
//!   `k8v4_dequantize_f32`, `deltanet_fused_kq_step_f32`, `rmsnorm_f32`, `swiglu_f32`,
//!   `rope_partial_f32`, `gemv_f32`, `residual_add_f32`).
//! - [`async_prefetch`]: Dual-stream overlapped `AsyncKVPrefetcher` (`compute_stream` + `copy_stream`).
//! - [`cuda_graph_decode`]: `PhotonCudaGraphDecoder` + `StaticDeltaNetRingBuffer` + `StaticKvArena`.
//! - [`kv_cuda`]: `CudaPhotonSemigroupRunner` + `CudaK8V4Store` + CPU parity & ExStrata `epsilon_A` helpers.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
pub mod driver;

pub mod async_prefetch;
pub mod cuda_graph_decode;
pub mod kernels;
pub mod kv_cuda;

pub use async_prefetch::{AsyncKVPrefetcher, PrefetchedKvBuffers};
pub use cuda_graph_decode::{
    CudaGraphDecodeConfig, PhotonCudaGraphDecoder, StaticDeltaNetRingBuffer, StaticKvArena,
};
pub use driver::{
    CudaBuffer, CudaContext, CudaDevice, CudaError, CudaEvent, CudaFunction, CudaGraph,
    CudaGraphExec, CudaModule, CudaPinnedBuffer, CudaPod, CudaStream, KernelArg,
};
pub use kernels::{BiasMode, KernelBgMode, LuxKernels, LUX_KERNELS_PTX};
pub use kv_cuda::{
    CudaK8V4Store, CudaPhotonSemigroupRunner, K8V4ParityReport, SemigroupParityReport,
};
