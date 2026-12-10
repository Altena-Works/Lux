//! Safe RAII CUDA Driver API wrapper over dynamically loaded `nvcuda.dll` (Windows) or
//! `libcuda.so.1` (Unix) — ZERO external crates.
//!
//! All `unsafe` FFI in the entire `lux-cuda` crate is strictly isolated inside this module.
//! Every public type and method is safe Rust with RAII cleanup (`Drop`) and thread-safe
//! primary-context binding (`cuDevicePrimaryCtxRetain` + `cuCtxSetCurrent`).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::ptr;
use std::slice;
use std::sync::{Arc, OnceLock};

/// Raw CUDA Driver API status code (`CUresult`).
pub type CuResult = c_int;
/// Raw CUDA device handle (`CUdevice`).
pub type CuDevice = c_int;
/// Raw 64-bit CUDA device pointer (`CUdeviceptr`).
pub type CuDevicePtr = u64;

const CUDA_SUCCESS: CuResult = 0;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
const CU_EVENT_DEFAULT: c_uint = 0x0;
const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x1;
/// Thread-local capture mode allows parallel test threads without capture isolation clashes.
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct CuUuid {
    bytes: [u8; 16],
}

/// Structured error returned by all `lux-cuda` operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaError {
    /// CUDA driver is absent, disabled via `CUDA_VISIBLE_DEVICES`, or no matching GPU exists.
    Unavailable(String),
    /// A CUDA Driver API call returned a non-zero `CUresult`.
    DriverError {
        fn_name: &'static str,
        code: CuResult,
        message: String,
    },
    /// Invalid user argument or configuration.
    InvalidArgument(String),
    /// Tensor/buffer shape mismatch.
    ShapeMismatch(String),
    /// Embedded PTX payload is missing or empty (e.g., built without `nvcc`).
    PtxMissing(String),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(msg) => write!(f, "CUDA unavailable: {msg}"),
            Self::DriverError {
                fn_name,
                code,
                message,
            } => write!(f, "CUDA driver error in {fn_name} (code {code}): {message}"),
            Self::InvalidArgument(msg) => write!(f, "invalid CUDA argument: {msg}"),
            Self::ShapeMismatch(msg) => write!(f, "CUDA shape mismatch: {msg}"),
            Self::PtxMissing(msg) => write!(f, "CUDA PTX unavailable: {msg}"),
        }
    }
}

impl std::error::Error for CudaError {}

// ---------------------------------------------------------------------------
// Dynamic library loader (zero external crates)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod dynlib {
    use std::ffi::{c_char, c_void, CStr};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
    }

    pub unsafe fn open_cuda_driver() -> Option<*mut c_void> {
        let candidates = [
            c"nvcuda.dll".as_ptr(),
            c"C:\\Windows\\System32\\nvcuda.dll".as_ptr(),
        ];
        for name in candidates {
            let h = LoadLibraryA(name);
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }

    pub unsafe fn get_symbol(handle: *mut c_void, name: &CStr) -> *const c_void {
        GetProcAddress(handle, name.as_ptr())
    }
}

#[cfg(unix)]
mod dynlib {
    use std::ffi::{c_char, c_int, c_void, CStr};

    const RTLD_LAZY: c_int = 1;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *const c_void;
    }

    pub unsafe fn open_cuda_driver() -> Option<*mut c_void> {
        let candidates = [
            b"libcuda.so.1\0".as_ptr() as *const c_char,
            b"libcuda.so\0".as_ptr() as *const c_char,
        ];
        for name in candidates {
            let h = dlopen(name, RTLD_LAZY);
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }

    pub unsafe fn get_symbol(handle: *mut c_void, name: &CStr) -> *const c_void {
        dlsym(handle, name.as_ptr())
    }
}

// ---------------------------------------------------------------------------
// CUDA Driver API function table
// ---------------------------------------------------------------------------

type FnCuInit = unsafe extern "system" fn(c_uint) -> CuResult;
type FnCuGetErrorName = unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult;
type FnCuGetErrorString = unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "system" fn(*mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceGetUuid = unsafe extern "system" fn(*mut CuUuid, CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "system" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRetain =
    unsafe extern "system" fn(*mut *mut c_void, CuDevice) -> CuResult;
type FnCuDevicePrimaryCtxRelease = unsafe extern "system" fn(CuDevice) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "system" fn() -> CuResult;
type FnCuMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult;
type FnCuMemAlloc = unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "system" fn(CuDevicePtr) -> CuResult;
type FnCuMemHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
type FnCuMemFreeHost = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuMemsetD8 = unsafe extern "system" fn(CuDevicePtr, u8, usize) -> CuResult;
type FnCuMemsetD8Async =
    unsafe extern "system" fn(CuDevicePtr, u8, usize, *mut c_void) -> CuResult;
type FnCuMemcpyHtoD = unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type FnCuMemcpyDtoD = unsafe extern "system" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "system" fn(CuDevicePtr, *const c_void, usize, *mut c_void) -> CuResult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize, *mut c_void) -> CuResult;
type FnCuMemcpyDtoDAsync =
    unsafe extern "system" fn(CuDevicePtr, CuDevicePtr, usize, *mut c_void) -> CuResult;
type FnCuStreamCreate = unsafe extern "system" fn(*mut *mut c_void, c_uint) -> CuResult;
type FnCuStreamDestroy = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuStreamWaitEvent = unsafe extern "system" fn(*mut c_void, *mut c_void, c_uint) -> CuResult;
type FnCuStreamBeginCapture = unsafe extern "system" fn(*mut c_void, c_int) -> CuResult;
type FnCuStreamEndCapture = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> CuResult;
type FnCuEventCreate = unsafe extern "system" fn(*mut *mut c_void, c_uint) -> CuResult;
type FnCuEventDestroy = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuEventRecord = unsafe extern "system" fn(*mut c_void, *mut c_void) -> CuResult;
type FnCuEventSynchronize = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuEventElapsedTime =
    unsafe extern "system" fn(*mut f32, *mut c_void, *mut c_void) -> CuResult;
type FnCuModuleLoadData = unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> CuResult;
type FnCuModuleUnload = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "system" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "system" fn(*mut *mut c_void, *mut c_void, u64) -> CuResult;
type FnCuGraphInstantiateV2 = unsafe extern "system" fn(
    *mut *mut c_void,
    *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> CuResult;
type FnCuGraphLaunch = unsafe extern "system" fn(*mut c_void, *mut c_void) -> CuResult;
type FnCuGraphExecDestroy = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuGraphDestroy = unsafe extern "system" fn(*mut c_void) -> CuResult;

struct DriverApi {
    cu_init: FnCuInit,
    cu_get_error_name: Option<FnCuGetErrorName>,
    cu_get_error_string: Option<FnCuGetErrorString>,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_get_uuid: Option<FnCuDeviceGetUuid>,
    cu_device_get_attribute: FnCuDeviceGetAttribute,
    cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    cu_mem_get_info: FnCuMemGetInfo,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_mem_host_alloc: FnCuMemHostAlloc,
    cu_mem_free_host: FnCuMemFreeHost,
    cu_memset_d8: FnCuMemsetD8,
    cu_memset_d8_async: FnCuMemsetD8Async,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_memcpy_dtod: FnCuMemcpyDtoD,
    cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_stream_begin_capture: FnCuStreamBeginCapture,
    cu_stream_end_capture: FnCuStreamEndCapture,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_event_synchronize: FnCuEventSynchronize,
    cu_event_elapsed_time: FnCuEventElapsedTime,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_graph_instantiate_with_flags: Option<FnCuGraphInstantiateWithFlags>,
    cu_graph_instantiate_v2: Option<FnCuGraphInstantiateV2>,
    cu_graph_launch: FnCuGraphLaunch,
    cu_graph_exec_destroy: FnCuGraphExecDestroy,
    cu_graph_destroy: FnCuGraphDestroy,
}

unsafe impl Send for DriverApi {}
unsafe impl Sync for DriverApi {}

static DRIVER_API: OnceLock<Result<DriverApi, CudaError>> = OnceLock::new();

unsafe fn load_sym<T: Copy>(handle: *mut c_void, names: &[&[u8]]) -> Result<T, CudaError> {
    for &raw in names {
        let cstr = CStr::from_bytes_with_nul(raw)
            .map_err(|_| CudaError::Unavailable("invalid symbol name".into()))?;
        let ptr = dynlib::get_symbol(handle, cstr);
        if !ptr.is_null() {
            return Ok(std::mem::transmute_copy(&ptr));
        }
    }
    let first = std::str::from_utf8(names[0]).unwrap_or("?").trim_end_matches('\0');
    Err(CudaError::Unavailable(format!(
        "required CUDA driver symbol '{first}' not found in nvcuda.dll"
    )))
}

unsafe fn try_load_sym<T: Copy>(handle: *mut c_void, names: &[&[u8]]) -> Option<T> {
    load_sym(handle, names).ok()
}

fn load_driver_api() -> Result<&'static DriverApi, CudaError> {
    let res = DRIVER_API.get_or_init(|| unsafe {
        let Some(handle) = dynlib::open_cuda_driver() else {
            return Err(CudaError::Unavailable(
                "could not load nvcuda.dll / libcuda.so.1".into(),
            ));
        };

        let api = DriverApi {
            cu_init: load_sym(handle, &[b"cuInit\0"])?,
            cu_get_error_name: try_load_sym(handle, &[b"cuGetErrorName\0"]),
            cu_get_error_string: try_load_sym(handle, &[b"cuGetErrorString\0"]),
            cu_device_get_count: load_sym(handle, &[b"cuDeviceGetCount\0"])?,
            cu_device_get: load_sym(handle, &[b"cuDeviceGet\0"])?,
            cu_device_get_name: load_sym(handle, &[b"cuDeviceGetName\0"])?,
            cu_device_get_uuid: try_load_sym(
                handle,
                &[b"cuDeviceGetUuid_v2\0", b"cuDeviceGetUuid\0"],
            ),
            cu_device_get_attribute: load_sym(handle, &[b"cuDeviceGetAttribute\0"])?,
            cu_device_primary_ctx_retain: load_sym(handle, &[b"cuDevicePrimaryCtxRetain\0"])?,
            cu_device_primary_ctx_release: load_sym(
                handle,
                &[b"cuDevicePrimaryCtxRelease_v2\0", b"cuDevicePrimaryCtxRelease\0"],
            )?,
            cu_ctx_set_current: load_sym(handle, &[b"cuCtxSetCurrent\0"])?,
            cu_ctx_synchronize: load_sym(handle, &[b"cuCtxSynchronize\0"])?,
            cu_mem_get_info: load_sym(handle, &[b"cuMemGetInfo_v2\0", b"cuMemGetInfo\0"])?,
            cu_mem_alloc: load_sym(handle, &[b"cuMemAlloc_v2\0", b"cuMemAlloc\0"])?,
            cu_mem_free: load_sym(handle, &[b"cuMemFree_v2\0", b"cuMemFree\0"])?,
            cu_mem_host_alloc: load_sym(handle, &[b"cuMemHostAlloc\0"])?,
            cu_mem_free_host: load_sym(handle, &[b"cuMemFreeHost\0"])?,
            cu_memset_d8: load_sym(handle, &[b"cuMemsetD8_v2\0", b"cuMemsetD8\0"])?,
            cu_memset_d8_async: load_sym(handle, &[b"cuMemsetD8Async\0"])?,
            cu_memcpy_htod: load_sym(handle, &[b"cuMemcpyHtoD_v2\0", b"cuMemcpyHtoD\0"])?,
            cu_memcpy_dtoh: load_sym(handle, &[b"cuMemcpyDtoH_v2\0", b"cuMemcpyDtoH\0"])?,
            cu_memcpy_dtod: load_sym(handle, &[b"cuMemcpyDtoD_v2\0", b"cuMemcpyDtoD\0"])?,
            cu_memcpy_htod_async: load_sym(
                handle,
                &[b"cuMemcpyHtoDAsync_v2\0", b"cuMemcpyHtoDAsync\0"],
            )?,
            cu_memcpy_dtoh_async: load_sym(
                handle,
                &[b"cuMemcpyDtoHAsync_v2\0", b"cuMemcpyDtoHAsync\0"],
            )?,
            cu_memcpy_dtod_async: load_sym(
                handle,
                &[b"cuMemcpyDtoDAsync_v2\0", b"cuMemcpyDtoDAsync\0"],
            )?,
            cu_stream_create: load_sym(handle, &[b"cuStreamCreate\0"])?,
            cu_stream_destroy: load_sym(handle, &[b"cuStreamDestroy_v2\0", b"cuStreamDestroy\0"])?,
            cu_stream_synchronize: load_sym(handle, &[b"cuStreamSynchronize\0"])?,
            cu_stream_wait_event: load_sym(handle, &[b"cuStreamWaitEvent\0"])?,
            cu_stream_begin_capture: load_sym(handle, &[b"cuStreamBeginCapture_v2\0"])?,
            cu_stream_end_capture: load_sym(handle, &[b"cuStreamEndCapture\0"])?,
            cu_event_create: load_sym(handle, &[b"cuEventCreate\0"])?,
            cu_event_destroy: load_sym(handle, &[b"cuEventDestroy_v2\0", b"cuEventDestroy\0"])?,
            cu_event_record: load_sym(handle, &[b"cuEventRecord\0"])?,
            cu_event_synchronize: load_sym(handle, &[b"cuEventSynchronize\0"])?,
            cu_event_elapsed_time: load_sym(handle, &[b"cuEventElapsedTime\0"])?,
            cu_module_load_data: load_sym(handle, &[b"cuModuleLoadData\0"])?,
            cu_module_unload: load_sym(handle, &[b"cuModuleUnload\0"])?,
            cu_module_get_function: load_sym(handle, &[b"cuModuleGetFunction\0"])?,
            cu_launch_kernel: load_sym(handle, &[b"cuLaunchKernel\0"])?,
            cu_graph_instantiate_with_flags: try_load_sym(
                handle,
                &[b"cuGraphInstantiateWithFlags\0"],
            ),
            cu_graph_instantiate_v2: try_load_sym(
                handle,
                &[b"cuGraphInstantiate_v2\0", b"cuGraphInstantiate\0"],
            ),
            cu_graph_launch: load_sym(handle, &[b"cuGraphLaunch\0"])?,
            cu_graph_exec_destroy: load_sym(handle, &[b"cuGraphExecDestroy\0"])?,
            cu_graph_destroy: load_sym(handle, &[b"cuGraphDestroy\0"])?,
        };

        let rc = (api.cu_init)(0);
        if rc != CUDA_SUCCESS {
            return Err(CudaError::Unavailable(format!(
                "cuInit(0) failed with code {rc}"
            )));
        }
        Ok(api)
    });

    match res {
        Ok(api) => Ok(api),
        Err(e) => Err(e.clone()),
    }
}

impl DriverApi {
    fn check(&self, fn_name: &'static str, code: CuResult) -> Result<(), CudaError> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let message = unsafe {
            let name = self.cu_get_error_name.and_then(|f| {
                let mut p: *const c_char = ptr::null();
                if f(code, &mut p) == CUDA_SUCCESS && !p.is_null() {
                    Some(CStr::from_ptr(p).to_string_lossy().into_owned())
                } else {
                    None
                }
            });
            let desc = self.cu_get_error_string.and_then(|f| {
                let mut p: *const c_char = ptr::null();
                if f(code, &mut p) == CUDA_SUCCESS && !p.is_null() {
                    Some(CStr::from_ptr(p).to_string_lossy().into_owned())
                } else {
                    None
                }
            });
            match (name, desc) {
                (Some(n), Some(d)) => format!("{n}: {d}"),
                (Some(n), None) => n,
                (None, Some(d)) => d,
                (None, None) => format!("CUresult({code})"),
            }
        };
        Err(CudaError::DriverError {
            fn_name,
            code,
            message,
        })
    }
}

// ---------------------------------------------------------------------------
// Defense-in-depth `CUDA_VISIBLE_DEVICES` parser
// ---------------------------------------------------------------------------

enum VisibleFilter {
    Unset,
    Disabled,
    Tokens(Vec<String>),
}

fn parse_visible_devices_env() -> VisibleFilter {
    let Ok(val) = std::env::var("CUDA_VISIBLE_DEVICES") else {
        return VisibleFilter::Unset;
    };
    let trimmed = val.trim();
    if trimmed.is_empty()
        || trimmed == "-1"
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("nodevfiles")
    {
        return VisibleFilter::Disabled;
    }
    let tokens: Vec<String> = trimmed
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() || tokens.iter().any(|t| t == "-1") {
        return VisibleFilter::Disabled;
    }
    VisibleFilter::Tokens(tokens)
}

fn format_uuid(uuid: CuUuid) -> String {
    let b = uuid.bytes;
    format!(
        "GPU-{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3],
        b[4], b[5],
        b[6], b[7],
        b[8], b[9],
        b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

fn query_raw_device(api: &'static DriverApi, raw_idx: c_int) -> Result<CudaDevice, CudaError> {
    let mut dev: CuDevice = 0;
    unsafe {
        api.check("cuDeviceGet", (api.cu_device_get)(&mut dev, raw_idx))?;
    }

    let mut name_buf = [0u8; 256];
    unsafe {
        api.check(
            "cuDeviceGetName",
            (api.cu_device_get_name)(
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len() as c_int,
                dev,
            ),
        )?;
    }
    let nul_pos = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
    let name = String::from_utf8_lossy(&name_buf[..nul_pos]).trim().to_string();

    let uuid = if let Some(get_uuid) = api.cu_device_get_uuid {
        let mut raw_uuid = CuUuid { bytes: [0u8; 16] };
        let rc = unsafe { get_uuid(&mut raw_uuid, dev) };
        if rc == CUDA_SUCCESS {
            format_uuid(raw_uuid)
        } else {
            String::new()
        }
    } else {
        String::new()
    };

    let mut sm_major: c_int = 0;
    let mut sm_minor: c_int = 0;
    unsafe {
        api.check(
            "cuDeviceGetAttribute(MAJOR)",
            (api.cu_device_get_attribute)(
                &mut sm_major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            ),
        )?;
        api.check(
            "cuDeviceGetAttribute(MINOR)",
            (api.cu_device_get_attribute)(
                &mut sm_minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            ),
        )?;
    }

    Ok(CudaDevice {
        raw: dev,
        logical_ordinal: raw_idx as usize,
        name,
        uuid,
        sm_major,
        sm_minor,
    })
}

fn enumerate_visible_devices() -> Result<Vec<CudaDevice>, CudaError> {
    let filter = parse_visible_devices_env();
    if matches!(filter, VisibleFilter::Disabled) {
        return Err(CudaError::Unavailable(
            "CUDA disabled by CUDA_VISIBLE_DEVICES".into(),
        ));
    }

    let api = load_driver_api()?;
    let mut raw_count: c_int = 0;
    unsafe {
        api.check("cuDeviceGetCount", (api.cu_device_get_count)(&mut raw_count))?;
    }
    if raw_count <= 0 {
        return Err(CudaError::Unavailable("no CUDA devices detected".into()));
    }

    let mut all_raw = Vec::with_capacity(raw_count as usize);
    for idx in 0..raw_count {
        all_raw.push(query_raw_device(api, idx)?);
    }

    match filter {
        VisibleFilter::Disabled => unreachable!(),
        VisibleFilter::Unset => Ok(all_raw),
        VisibleFilter::Tokens(tokens) => {
            let mut matched = Vec::new();
            for (logical, tok) in tokens.iter().enumerate() {
                if tok.len() >= 4 && tok[..4].eq_ignore_ascii_case("GPU-") {
                    let tok_lower = tok.to_ascii_lowercase();
                    if let Some(dev) = all_raw
                        .iter()
                        .find(|d| d.uuid.to_ascii_lowercase().starts_with(&tok_lower))
                    {
                        let mut d = dev.clone();
                        d.logical_ordinal = logical;
                        matched.push(d);
                    }
                } else if let Ok(num) = tok.parse::<usize>() {
                    // If nvcuda.dll already filtered CUDA_VISIBLE_DEVICES, raw_count may be
                    // <= tokens.len() and logical index maps to raw ordinal `logical`.
                    let picked = if num < all_raw.len() {
                        Some(&all_raw[num])
                    } else if logical < all_raw.len() {
                        Some(&all_raw[logical])
                    } else {
                        None
                    };
                    if let Some(dev) = picked {
                        let mut d = dev.clone();
                        d.logical_ordinal = logical;
                        matched.push(d);
                    }
                }
            }
            if matched.is_empty() {
                return Err(CudaError::Unavailable(format!(
                    "no CUDA device matched CUDA_VISIBLE_DEVICES={}",
                    tokens.join(",")
                )));
            }
            Ok(matched)
        }
    }
}

// ---------------------------------------------------------------------------
// Public Safe Types: CudaDevice, CudaContext, CudaStream, CudaEvent
// ---------------------------------------------------------------------------

/// Metadata & handle for a visible CUDA device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDevice {
    raw: CuDevice,
    logical_ordinal: usize,
    name: String,
    uuid: String,
    sm_major: i32,
    sm_minor: i32,
}

impl CudaDevice {
    /// Returns true if at least one CUDA device is visible and usable.
    pub fn is_available() -> bool {
        Self::visible_devices().map(|v| !v.is_empty()).unwrap_or(false)
    }

    /// Returns all currently visible CUDA devices (honoring `CUDA_VISIBLE_DEVICES`).
    pub fn visible_devices() -> Result<Vec<Self>, CudaError> {
        enumerate_visible_devices()
    }

    /// Returns the number of visible CUDA devices.
    pub fn count() -> Result<usize, CudaError> {
        Ok(enumerate_visible_devices()?.len())
    }

    /// Opens the visible CUDA device at `logical_ordinal` (0 is the first visible device).
    pub fn open(logical_ordinal: usize) -> Result<Self, CudaError> {
        let devs = enumerate_visible_devices()?;
        devs.into_iter().nth(logical_ordinal).ok_or_else(|| {
            CudaError::Unavailable(format!(
                "requested CUDA device ordinal {logical_ordinal} is out of range"
            ))
        })
    }

    pub fn logical_ordinal(&self) -> usize {
        self.logical_ordinal
    }

    pub fn raw_ordinal(&self) -> i32 {
        self.raw
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn uuid(&self) -> &str {
        &self.uuid
    }

    pub fn sm_major(&self) -> i32 {
        self.sm_major
    }

    pub fn sm_minor(&self) -> i32 {
        self.sm_minor
    }

    pub fn sm_arch(&self) -> String {
        format!("sm_{}{}", self.sm_major, self.sm_minor)
    }

    /// Queries `(free_bytes, total_bytes)` on this device by briefly binding its primary context.
    pub fn memory_info(&self) -> Result<(usize, usize), CudaError> {
        let ctx = CudaContext::from_device(self.clone())?;
        ctx.memory_info()
    }
}

struct CudaContextInner {
    api: &'static DriverApi,
    device: CudaDevice,
    raw_ctx: *mut c_void,
}

unsafe impl Send for CudaContextInner {}
unsafe impl Sync for CudaContextInner {}

impl Drop for CudaContextInner {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cu_device_primary_ctx_release)(self.device.raw);
        }
    }
}

/// Reference-counted RAII CUDA primary context. Safe to clone and share across threads.
#[derive(Clone)]
pub struct CudaContext {
    inner: Arc<CudaContextInner>,
}

impl fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaContext")
            .field("device", &self.inner.device)
            .finish()
    }
}

impl CudaContext {
    /// Retains and binds the primary CUDA context for visible device `logical_ordinal`.
    pub fn new(logical_ordinal: usize) -> Result<Self, CudaError> {
        let device = CudaDevice::open(logical_ordinal)?;
        Self::from_device(device)
    }

    /// Retains and binds the primary CUDA context for an already-resolved [`CudaDevice`].
    pub fn from_device(device: CudaDevice) -> Result<Self, CudaError> {
        let api = load_driver_api()?;
        let mut raw_ctx: *mut c_void = ptr::null_mut();
        unsafe {
            api.check(
                "cuDevicePrimaryCtxRetain",
                (api.cu_device_primary_ctx_retain)(&mut raw_ctx, device.raw),
            )?;
            if let Err(e) = api.check("cuCtxSetCurrent", (api.cu_ctx_set_current)(raw_ctx)) {
                let _ = (api.cu_device_primary_ctx_release)(device.raw);
                return Err(e);
            }
        }
        Ok(Self {
            inner: Arc::new(CudaContextInner {
                api,
                device,
                raw_ctx,
            }),
        })
    }

    pub fn device(&self) -> &CudaDevice {
        &self.inner.device
    }

    /// Binds this context as current on the calling host thread.
    pub fn make_current(&self) -> Result<(), CudaError> {
        unsafe {
            self.inner.api.check(
                "cuCtxSetCurrent",
                (self.inner.api.cu_ctx_set_current)(self.inner.raw_ctx),
            )
        }
    }

    /// Queries `(free_bytes, total_bytes)` of GPU memory on this context's device.
    pub fn memory_info(&self) -> Result<(usize, usize), CudaError> {
        self.make_current()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        unsafe {
            self.inner.api.check(
                "cuMemGetInfo_v2",
                (self.inner.api.cu_mem_get_info)(&mut free, &mut total),
            )?;
        }
        Ok((free, total))
    }

    /// Synchronizes all work on the current CUDA context.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.make_current()?;
        unsafe {
            self.inner
                .api
                .check("cuCtxSynchronize", (self.inner.api.cu_ctx_synchronize)())
        }
    }

    /// Creates a new non-blocking CUDA stream.
    pub fn create_stream(&self) -> Result<CudaStream, CudaError> {
        self.make_current()?;
        let mut raw: *mut c_void = ptr::null_mut();
        unsafe {
            self.inner.api.check(
                "cuStreamCreate",
                (self.inner.api.cu_stream_create)(&mut raw, CU_STREAM_NON_BLOCKING),
            )?;
        }
        Ok(CudaStream {
            ctx: self.clone(),
            raw,
        })
    }

    /// Creates a CUDA event (with timing enabled or disabled).
    pub fn create_event(&self, enable_timing: bool) -> Result<CudaEvent, CudaError> {
        self.make_current()?;
        let flags = if enable_timing {
            CU_EVENT_DEFAULT
        } else {
            CU_EVENT_DISABLE_TIMING
        };
        let mut raw: *mut c_void = ptr::null_mut();
        unsafe {
            self.inner.api.check(
                "cuEventCreate",
                (self.inner.api.cu_event_create)(&mut raw, flags),
            )?;
        }
        Ok(CudaEvent {
            ctx: self.clone(),
            raw,
        })
    }

    /// Loads a PTX module string into the CUDA driver (JIT-compiled for this GPU SM arch).
    pub fn load_ptx(&self, ptx: &str) -> Result<CudaModule, CudaError> {
        if ptx.trim().is_empty() {
            return Err(CudaError::PtxMissing(
                "embedded lux_kernels.ptx is empty (rebuild with nvcc available)".into(),
            ));
        }
        self.make_current()?;
        let c_ptx = CString::new(ptx)
            .map_err(|_| CudaError::InvalidArgument("PTX contains interior NUL byte".into()))?;
        let mut raw_mod: *mut c_void = ptr::null_mut();
        unsafe {
            self.inner.api.check(
                "cuModuleLoadData",
                (self.inner.api.cu_module_load_data)(&mut raw_mod, c_ptx.as_ptr() as *const c_void),
            )?;
        }
        Ok(CudaModule {
            inner: Arc::new(CudaModuleInner {
                ctx: self.clone(),
                raw: raw_mod,
            }),
        })
    }

    /// Allocates a zero-initialized GPU buffer of `len` elements of type `T`.
    pub fn alloc_zeros<T: CudaPod>(&self, len: usize) -> Result<CudaBuffer<T>, CudaError> {
        self.make_current()?;
        let nbytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| CudaError::InvalidArgument("allocation size overflow".into()))?;
        if nbytes == 0 {
            return Ok(CudaBuffer {
                ctx: self.clone(),
                raw_ptr: 0,
                len: 0,
                _marker: PhantomData,
            });
        }
        let mut ptr_dev: CuDevicePtr = 0;
        unsafe {
            self.inner.api.check(
                "cuMemAlloc_v2",
                (self.inner.api.cu_mem_alloc)(&mut ptr_dev, nbytes),
            )?;
            if let Err(e) = self.inner.api.check(
                "cuMemsetD8_v2",
                (self.inner.api.cu_memset_d8)(ptr_dev, 0, nbytes),
            ) {
                let _ = (self.inner.api.cu_mem_free)(ptr_dev);
                return Err(e);
            }
            // cuMemsetD8_v2 executes asynchronously on stream 0; synchronize so subsequent
            // launches on CU_STREAM_NON_BLOCKING streams cannot race with the zero-fill.
            self.inner.api.check(
                "cuStreamSynchronize",
                (self.inner.api.cu_stream_synchronize)(ptr::null_mut()),
            )?;
        }
        Ok(CudaBuffer {
            ctx: self.clone(),
            raw_ptr: ptr_dev,
            len,
            _marker: PhantomData,
        })
    }

    /// Allocates a GPU buffer and synchronously copies `src` from host RAM to device VRAM.
    pub fn htod_copy<T: CudaPod>(&self, src: &[T]) -> Result<CudaBuffer<T>, CudaError> {
        let mut buf = self.alloc_zeros::<T>(src.len())?;
        if !src.is_empty() {
            buf.copy_from_host(src)?;
        }
        Ok(buf)
    }

    /// Allocates a page-locked (pinned) host buffer for true async PCIe DMA transfers.
    pub fn alloc_pinned<T: CudaPod>(&self, len: usize) -> Result<CudaPinnedBuffer<T>, CudaError> {
        self.make_current()?;
        let nbytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| CudaError::InvalidArgument("pinned allocation size overflow".into()))?;
        if nbytes == 0 {
            return Ok(CudaPinnedBuffer {
                ctx: self.clone(),
                raw_ptr: ptr::null_mut(),
                len: 0,
                _marker: PhantomData,
            });
        }
        let mut host_ptr: *mut c_void = ptr::null_mut();
        unsafe {
            self.inner.api.check(
                "cuMemHostAlloc",
                (self.inner.api.cu_mem_host_alloc)(&mut host_ptr, nbytes, CU_MEMHOSTALLOC_PORTABLE),
            )?;
            ptr::write_bytes(host_ptr as *mut u8, 0, nbytes);
        }
        Ok(CudaPinnedBuffer {
            ctx: self.clone(),
            raw_ptr: host_ptr,
            len,
            _marker: PhantomData,
        })
    }
}

/// Sealed marker trait for plain-old-data scalar types safely transferable to/from CUDA VRAM.
pub trait CudaPod: Copy + Default + Send + Sync + 'static + sealed::Sealed {}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for i8 {}
    impl Sealed for u8 {}
    impl Sealed for i16 {}
    impl Sealed for u16 {}
    impl Sealed for i32 {}
    impl Sealed for u32 {}
    impl Sealed for i64 {}
    impl Sealed for u64 {}
}

impl CudaPod for f32 {}
impl CudaPod for f64 {}
impl CudaPod for i8 {}
impl CudaPod for u8 {}
impl CudaPod for i16 {}
impl CudaPod for u16 {}
impl CudaPod for i32 {}
impl CudaPod for u32 {}
impl CudaPod for i64 {}
impl CudaPod for u64 {}

/// RAII page-locked (pinned) host buffer allocated via `cuMemHostAlloc`.
pub struct CudaPinnedBuffer<T: CudaPod> {
    ctx: CudaContext,
    raw_ptr: *mut c_void,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: CudaPod> Send for CudaPinnedBuffer<T> {}

impl<T: CudaPod> CudaPinnedBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 || self.raw_ptr.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.raw_ptr as *const T, self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 || self.raw_ptr.is_null() {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.raw_ptr as *mut T, self.len) }
        }
    }

    pub fn copy_from_slice(&mut self, src: &[T]) -> Result<(), CudaError> {
        if src.len() != self.len {
            return Err(CudaError::ShapeMismatch(format!(
                "pinned copy length mismatch: src={} vs dst={}",
                src.len(),
                self.len
            )));
        }
        self.as_mut_slice().copy_from_slice(src);
        Ok(())
    }
}

impl<T: CudaPod> Drop for CudaPinnedBuffer<T> {
    fn drop(&mut self) {
        if !self.raw_ptr.is_null() {
            let _ = self.ctx.make_current();
            unsafe {
                let _ = (self.ctx.inner.api.cu_mem_free_host)(self.raw_ptr);
            }
        }
    }
}

/// RAII typed GPU device buffer (`CUdeviceptr`) with invariant `device_ptr()` across copies.
pub struct CudaBuffer<T: CudaPod> {
    ctx: CudaContext,
    raw_ptr: CuDevicePtr,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: CudaPod> Send for CudaBuffer<T> {}

impl<T: CudaPod> CudaBuffer<T> {
    /// Returns the raw 64-bit GPU virtual address (guaranteed invariant for the buffer's lifetime).
    #[inline]
    pub fn device_ptr(&self) -> u64 {
        self.raw_ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn nbytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// Synchronous Host -> Device copy (`cuMemcpyHtoD_v2`).
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<(), CudaError> {
        if src.len() != self.len {
            return Err(CudaError::ShapeMismatch(format!(
                "H2D copy length mismatch: src={} vs dst={}",
                src.len(),
                self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuMemcpyHtoD_v2",
                (self.ctx.inner.api.cu_memcpy_htod)(
                    self.raw_ptr,
                    src.as_ptr() as *const c_void,
                    self.nbytes(),
                ),
            )
        }
    }

    /// Synchronous Device -> Host copy (`cuMemcpyDtoH_v2`).
    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<(), CudaError> {
        if dst.len() != self.len {
            return Err(CudaError::ShapeMismatch(format!(
                "D2H copy length mismatch: dst={} vs src={}",
                dst.len(),
                self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuMemcpyDtoH_v2",
                (self.ctx.inner.api.cu_memcpy_dtoh)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.raw_ptr,
                    self.nbytes(),
                ),
            )
        }
    }

    /// Convenience synchronous Device -> Host download into a newly allocated `Vec<T>`.
    pub fn to_host_vec(&self) -> Result<Vec<T>, CudaError> {
        let mut out = vec![T::default(); self.len];
        self.copy_to_host(&mut out)?;
        Ok(out)
    }

    /// Synchronous Device -> Device copy (`cuMemcpyDtoD_v2`).
    pub fn copy_from_device(&mut self, src: &CudaBuffer<T>) -> Result<(), CudaError> {
        if src.len != self.len {
            return Err(CudaError::ShapeMismatch(format!(
                "D2D copy length mismatch: src={} vs dst={}",
                src.len, self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuMemcpyDtoD_v2",
                (self.ctx.inner.api.cu_memcpy_dtod)(self.raw_ptr, src.raw_ptr, self.nbytes()),
            )
        }
    }

    /// Asynchronous Host -> Device copy on `stream` (`cuMemcpyHtoDAsync_v2`).
    pub fn copy_from_host_async(
        &mut self,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if src.len() != self.len {
            return Err(CudaError::ShapeMismatch(format!(
                "async H2D copy length mismatch: src={} vs dst={}",
                src.len(),
                self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuMemcpyHtoDAsync_v2",
                (self.ctx.inner.api.cu_memcpy_htod_async)(
                    self.raw_ptr,
                    src.as_ptr() as *const c_void,
                    self.nbytes(),
                    stream.raw,
                ),
            )
        }
    }

    /// Asynchronous Pinned-Host -> Device DMA copy on `stream`.
    pub fn copy_from_pinned_async(
        &mut self,
        src: &CudaPinnedBuffer<T>,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if src.len != self.len {
            return Err(CudaError::ShapeMismatch(format!(
                "async pinned H2D length mismatch: src={} vs dst={}",
                src.len, self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuMemcpyHtoDAsync_v2",
                (self.ctx.inner.api.cu_memcpy_htod_async)(
                    self.raw_ptr,
                    src.raw_ptr as *const c_void,
                    self.nbytes(),
                    stream.raw,
                ),
            )
        }
    }

    /// Asynchronous Device -> Host copy on `stream` (`cuMemcpyDtoHAsync_v2`).
    pub fn copy_to_host_async(
        &self,
        dst: &mut [T],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if dst.len() != self.len {
            return Err(CudaError::ShapeMismatch(format!(
                "async D2H copy length mismatch: dst={} vs src={}",
                dst.len(),
                self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuMemcpyDtoHAsync_v2",
                (self.ctx.inner.api.cu_memcpy_dtoh_async)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.raw_ptr,
                    self.nbytes(),
                    stream.raw,
                ),
            )
        }
    }

    /// Asynchronous Device -> Device copy on `stream` (`cuMemcpyDtoDAsync_v2`).
    pub fn copy_from_device_async(
        &mut self,
        src: &CudaBuffer<T>,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if src.len != self.len {
            return Err(CudaError::ShapeMismatch(format!(
                "async D2D copy length mismatch: src={} vs dst={}",
                src.len, self.len
            )));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuMemcpyDtoDAsync_v2",
                (self.ctx.inner.api.cu_memcpy_dtod_async)(
                    self.raw_ptr,
                    src.raw_ptr,
                    self.nbytes(),
                    stream.raw,
                ),
            )
        }
    }

    /// Asynchronous sub-slice Device -> Device copy (`count_elems` elements starting at offsets).
    /// Ideal for O(1) GPU ring-buffer snapshot and rollback without reallocating pointers.
    pub fn copy_from_device_slice_async(
        &mut self,
        dst_offset_elems: usize,
        src: &CudaBuffer<T>,
        src_offset_elems: usize,
        count_elems: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if dst_offset_elems.saturating_add(count_elems) > self.len
            || src_offset_elems.saturating_add(count_elems) > src.len
        {
            return Err(CudaError::ShapeMismatch(format!(
                "D2D slice copy out of bounds (dst_off={dst_offset_elems}, src_off={src_offset_elems}, count={count_elems}, dst_len={}, src_len={})",
                self.len, src.len
            )));
        }
        if count_elems == 0 {
            return Ok(());
        }
        let elem_sz = std::mem::size_of::<T>() as u64;
        let dst_ptr = self.raw_ptr + (dst_offset_elems as u64) * elem_sz;
        let src_ptr = src.raw_ptr + (src_offset_elems as u64) * elem_sz;
        let nbytes = count_elems * std::mem::size_of::<T>();
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuMemcpyDtoDAsync_v2",
                (self.ctx.inner.api.cu_memcpy_dtod_async)(dst_ptr, src_ptr, nbytes, stream.raw),
            )
        }
    }

    /// Asynchronously zeroes this buffer on `stream`.
    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<(), CudaError> {
        if self.len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuMemsetD8Async",
                (self.ctx.inner.api.cu_memset_d8_async)(
                    self.raw_ptr,
                    0,
                    self.nbytes(),
                    stream.raw,
                ),
            )
        }
    }
}

impl<T: CudaPod> Drop for CudaBuffer<T> {
    fn drop(&mut self) {
        if self.raw_ptr != 0 {
            let _ = self.ctx.make_current();
            unsafe {
                let _ = (self.ctx.inner.api.cu_mem_free)(self.raw_ptr);
            }
        }
    }
}

/// RAII non-blocking CUDA stream (`CUstream`).
pub struct CudaStream {
    ctx: CudaContext,
    raw: *mut c_void,
}

unsafe impl Send for CudaStream {}

impl CudaStream {
    pub fn context(&self) -> &CudaContext {
        &self.ctx
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuStreamSynchronize",
                (self.ctx.inner.api.cu_stream_synchronize)(self.raw),
            )
        }
    }

    pub fn wait_event(&self, event: &CudaEvent) -> Result<(), CudaError> {
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuStreamWaitEvent",
                (self.ctx.inner.api.cu_stream_wait_event)(self.raw, event.raw, 0),
            )
        }
    }

    pub fn record_event(&self, event: &CudaEvent) -> Result<(), CudaError> {
        event.record(self)
    }

    /// Begins CUDA Graph capture on this stream (`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`).
    pub fn begin_capture(&self) -> Result<(), CudaError> {
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuStreamBeginCapture_v2",
                (self.ctx.inner.api.cu_stream_begin_capture)(
                    self.raw,
                    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                ),
            )
        }
    }

    /// Ends CUDA Graph capture on this stream and returns the captured [`CudaGraph`].
    pub fn end_capture(&self) -> Result<CudaGraph, CudaError> {
        self.ctx.make_current()?;
        let mut raw_graph: *mut c_void = ptr::null_mut();
        unsafe {
            self.ctx.inner.api.check(
                "cuStreamEndCapture",
                (self.ctx.inner.api.cu_stream_end_capture)(self.raw, &mut raw_graph),
            )?;
        }
        Ok(CudaGraph {
            ctx: self.ctx.clone(),
            raw: raw_graph,
        })
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            unsafe {
                let _ = (self.ctx.inner.api.cu_stream_destroy)(self.raw);
            }
        }
    }
}

/// RAII CUDA Event (`CUevent`) for cross-stream synchronization and GPU kernel timing.
pub struct CudaEvent {
    ctx: CudaContext,
    raw: *mut c_void,
}

unsafe impl Send for CudaEvent {}

impl CudaEvent {
    pub fn record(&self, stream: &CudaStream) -> Result<(), CudaError> {
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuEventRecord",
                (self.ctx.inner.api.cu_event_record)(self.raw, stream.raw),
            )
        }
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuEventSynchronize",
                (self.ctx.inner.api.cu_event_synchronize)(self.raw),
            )
        }
    }

    /// Elapsed milliseconds between `self` (start) and `end` (both must have timing enabled).
    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f32, CudaError> {
        self.ctx.make_current()?;
        let mut ms: f32 = 0.0;
        unsafe {
            self.ctx.inner.api.check(
                "cuEventElapsedTime",
                (self.ctx.inner.api.cu_event_elapsed_time)(&mut ms, self.raw, end.raw),
            )?;
        }
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            unsafe {
                let _ = (self.ctx.inner.api.cu_event_destroy)(self.raw);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Modules, Kernels, and Safe KernelArg Packing
// ---------------------------------------------------------------------------

struct CudaModuleInner {
    ctx: CudaContext,
    raw: *mut c_void,
}

unsafe impl Send for CudaModuleInner {}
unsafe impl Sync for CudaModuleInner {}

impl Drop for CudaModuleInner {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            unsafe {
                let _ = (self.ctx.inner.api.cu_module_unload)(self.raw);
            }
        }
    }
}

/// RAII loaded CUDA PTX module (`CUmodule`).
#[derive(Clone)]
pub struct CudaModule {
    inner: Arc<CudaModuleInner>,
}

impl CudaModule {
    /// Looks up a kernel entry point (`extern "C" __global__`) by symbol name.
    pub fn function(&self, name: &str) -> Result<CudaFunction, CudaError> {
        self.inner.ctx.make_current()?;
        let c_name = CString::new(name)
            .map_err(|_| CudaError::InvalidArgument("kernel name contains NUL byte".into()))?;
        let mut raw_fn: *mut c_void = ptr::null_mut();
        unsafe {
            self.inner.ctx.inner.api.check(
                "cuModuleGetFunction",
                (self.inner.ctx.inner.api.cu_module_get_function)(
                    &mut raw_fn,
                    self.inner.raw,
                    c_name.as_ptr(),
                ),
            )?;
        }
        Ok(CudaFunction {
            _module: self.clone(),
            raw: raw_fn,
        })
    }
}

/// Typed scalar or device-pointer argument for safe `cuLaunchKernel` invocation.
#[derive(Clone, Copy, Debug)]
pub enum KernelArg {
    Ptr(u64),
    I32(i32),
    U32(u32),
    I64(i64),
    F32(f32),
    F64(f64),
}

impl KernelArg {
    pub fn null_ptr() -> Self {
        Self::Ptr(0)
    }

    pub fn buffer<T: CudaPod>(buf: &CudaBuffer<T>) -> Self {
        Self::Ptr(buf.device_ptr())
    }

    pub fn opt_buffer<T: CudaPod>(buf: Option<&CudaBuffer<T>>) -> Self {
        match buf {
            Some(b) => Self::Ptr(b.device_ptr()),
            None => Self::Ptr(0),
        }
    }
}

/// Handle to a compiled CUDA kernel function (`CUfunction`), keeping its parent module alive.
#[derive(Clone)]
pub struct CudaFunction {
    _module: CudaModule,
    raw: *mut c_void,
}

unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

#[repr(C)]
union RawArgSlot {
    u64_val: u64,
    i32_val: i32,
    u32_val: u32,
    i64_val: i64,
    f32_val: f32,
    f64_val: f64,
}

impl CudaFunction {
    /// Launches this kernel on `stream` with safe typed arguments.
    pub fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        stream: &CudaStream,
        args: &[KernelArg],
    ) -> Result<(), CudaError> {
        if grid.contains(&0) || block.contains(&0) {
            return Err(CudaError::InvalidArgument(format!(
                "grid {grid:?} and block {block:?} dimensions must all be > 0"
            )));
        }
        stream.ctx.make_current()?;

        let mut slots: Vec<RawArgSlot> = Vec::with_capacity(args.len());
        for &arg in args {
            let slot = match arg {
                KernelArg::Ptr(p) => RawArgSlot { u64_val: p },
                KernelArg::I32(v) => RawArgSlot { i32_val: v },
                KernelArg::U32(v) => RawArgSlot { u32_val: v },
                KernelArg::I64(v) => RawArgSlot { i64_val: v },
                KernelArg::F32(v) => RawArgSlot { f32_val: v },
                KernelArg::F64(v) => RawArgSlot { f64_val: v },
            };
            slots.push(slot);
        }

        let mut ptrs: Vec<*mut c_void> = slots
            .iter_mut()
            .map(|s| s as *mut RawArgSlot as *mut c_void)
            .collect();

        unsafe {
            stream.ctx.inner.api.check(
                "cuLaunchKernel",
                (stream.ctx.inner.api.cu_launch_kernel)(
                    self.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared_mem_bytes,
                    stream.raw,
                    ptrs.as_mut_ptr(),
                    ptr::null_mut(),
                ),
            )
        }
    }
}

// ---------------------------------------------------------------------------
// CUDA Graph & Executable Graph
// ---------------------------------------------------------------------------

/// RAII captured CUDA Graph (`CUgraph`).
pub struct CudaGraph {
    ctx: CudaContext,
    raw: *mut c_void,
}

unsafe impl Send for CudaGraph {}

impl CudaGraph {
    /// Instantiates this captured graph into an executable [`CudaGraphExec`].
    pub fn instantiate(&self) -> Result<CudaGraphExec, CudaError> {
        self.ctx.make_current()?;
        let mut raw_exec: *mut c_void = ptr::null_mut();
        let api = self.ctx.inner.api;
        if let Some(f) = api.cu_graph_instantiate_with_flags {
            unsafe {
                api.check(
                    "cuGraphInstantiateWithFlags",
                    f(&mut raw_exec, self.raw, 0u64),
                )?;
            }
        } else if let Some(f) = api.cu_graph_instantiate_v2 {
            unsafe {
                api.check(
                    "cuGraphInstantiate_v2",
                    f(&mut raw_exec, self.raw, ptr::null_mut(), ptr::null_mut(), 0),
                )?;
            }
        } else {
            return Err(CudaError::Unavailable(
                "cuGraphInstantiateWithFlags / cuGraphInstantiate_v2 unavailable in driver".into(),
            ));
        }
        Ok(CudaGraphExec {
            ctx: self.ctx.clone(),
            raw: raw_exec,
        })
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            unsafe {
                let _ = (self.ctx.inner.api.cu_graph_destroy)(self.raw);
            }
        }
    }
}

/// RAII instantiated executable CUDA Graph (`CUgraphExec`).
pub struct CudaGraphExec {
    ctx: CudaContext,
    raw: *mut c_void,
}

unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    /// Replays the entire captured GPU graph in a single driver call (`cuGraphLaunch`).
    pub fn launch(&self, stream: &CudaStream) -> Result<(), CudaError> {
        self.ctx.make_current()?;
        unsafe {
            self.ctx.inner.api.check(
                "cuGraphLaunch",
                (self.ctx.inner.api.cu_graph_launch)(self.raw, stream.raw),
            )
        }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            unsafe {
                let _ = (self.ctx.inner.api.cu_graph_exec_destroy)(self.raw);
            }
        }
    }
}
