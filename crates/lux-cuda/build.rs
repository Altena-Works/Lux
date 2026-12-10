//! Build script for `lux-cuda`: locates `nvcc` and compiles `kernels/lux_kernels.cu`
//! into `$OUT_DIR/lux_kernels.ptx` targeting `compute_80` (so the NVIDIA driver JIT-compiles
//! cleanly to sm_80 / sm_89 / sm_120 without requiring Triton or external crates).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let kernel_src = manifest_dir.join("kernels").join("lux_kernels.cu");
    let ptx_out = out_dir.join("lux_kernels.ptx");

    println!("cargo:rerun-if-changed={}", kernel_src.display());
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=LUX_CUDA_CCBIN");

    let Some(nvcc) = find_nvcc() else {
        // Allow CPU-only workspace compilation on hosts without CUDA Toolkit installed.
        println!(
            "cargo:warning=nvcc not found; emitting empty lux_kernels.ptx placeholder (GPU execution unavailable)"
        );
        fs::write(&ptx_out, "").expect("write placeholder lux_kernels.ptx");
        return;
    };

    let mut cmd = Command::new(&nvcc);
    cmd.arg("--ptx")
        .arg("-arch=compute_80")
        .arg("-O3");

    #[cfg(windows)]
    {
        if let Some(ccbin) = find_msvc_bindir() {
            cmd.arg("-ccbin").arg(&ccbin);
            cmd.arg("-allow-unsupported-compiler");
        }
    }

    cmd.arg(&kernel_src).arg("-o").arg(&ptx_out);

    let output = cmd.output().unwrap_or_else(|e| {
        panic!("failed to spawn nvcc at '{}': {e}", nvcc.display());
    });

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!(
            "nvcc PTX compilation failed (status {:?}) using '{}':\n--- stdout ---\n{}\n--- stderr ---\n{}",
            output.status.code(),
            nvcc.display(),
            stdout,
            stderr
        );
    }

    let meta = fs::metadata(&ptx_out).expect("lux_kernels.ptx must exist after nvcc success");
    assert!(
        meta.len() > 0,
        "nvcc produced an empty PTX file at '{}'",
        ptx_out.display()
    );
}

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("NVCC") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }

    let exe_name = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };

    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let p = PathBuf::from(cuda_path).join("bin").join(exe_name);
        if p.is_file() {
            return Some(p);
        }
    }

    #[cfg(windows)]
    {
        let preferred = PathBuf::from(
            "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe",
        );
        if preferred.is_file() {
            return Some(preferred);
        }

        let toolkit_root = Path::new("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA");
        if let Ok(entries) = fs::read_dir(toolkit_root) {
            let mut candidates: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("bin").join("nvcc.exe"))
                .filter(|p| p.is_file())
                .collect();
            candidates.sort();
            if let Some(latest) = candidates.pop() {
                return Some(latest);
            }
        }
    }

    #[cfg(unix)]
    {
        for p in ["/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"] {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }

    // Fallback: search PATH
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

#[cfg(windows)]
fn find_msvc_bindir() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("LUX_CUDA_CCBIN") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return Some(p);
        }
    }

    // Check if cl.exe is already on PATH
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            if dir.join("cl.exe").is_file() {
                return Some(dir);
            }
        }
    }

    // Search standard Visual Studio install roots (newest version first)
    let vs_roots = [
        Path::new("C:/Program Files/Microsoft Visual Studio"),
        Path::new("C:/Program Files (x86)/Microsoft Visual Studio"),
    ];
    let editions = ["Enterprise", "Professional", "Community", "BuildTools"];

    let mut found: Vec<PathBuf> = Vec::new();
    for root in vs_roots {
        let Ok(years) = fs::read_dir(root) else {
            continue;
        };
        for year_entry in years.flatten() {
            for edition in editions {
                let msvc_dir = year_entry.path().join(edition).join("VC/Tools/MSVC");
                let Ok(versions) = fs::read_dir(&msvc_dir) else {
                    continue;
                };
                for ver_entry in versions.flatten() {
                    let bin_dir = ver_entry.path().join("bin/Hostx64/x64");
                    if bin_dir.join("cl.exe").is_file() {
                        found.push(bin_dir);
                    }
                }
            }
        }
    }
    found.sort();
    found.pop()
}
