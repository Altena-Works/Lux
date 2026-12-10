//! CPU-safe & RTX 5070 Ti real GPU parity tests for `lux-cuda` (R8).

use lux_cuda::{
    AsyncKVPrefetcher, BiasMode, CudaContext, CudaDevice, CudaK8V4Store,
    CudaPhotonSemigroupRunner, KernelBgMode, LuxKernels, LUX_KERNELS_PTX,
};
use lux_math::gqa_folded::gqa_folded_attention_f32;
use lux_math::semigroup_v09::{build_photon_block_summary, SummaryPrecision};

fn make_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u - 0.5) * 1.6);
    }
    out
}

#[test]
fn ptx_embedded_and_valid_header() {
    assert!(!LUX_KERNELS_PTX.is_empty(), "PTX must be non-empty");
    assert!(
        LUX_KERNELS_PTX.contains(".version") && LUX_KERNELS_PTX.contains("gqa_folded_attention_f32"),
        "PTX must contain compiled Lux kernels"
    );
}

#[test]
fn gpu_parity_suite_or_graceful_cpu_skip() {
    let dev = match CudaDevice::open(0) {
        Ok(d) => d,
        Err(_) => {
            // Expected when CUDA_VISIBLE_DEVICES=-1 (CPU-only CI / test runs).
            return;
        }
    };
    let name = dev.name();
    println!("[lux-cuda] Running real GPU parity on: {name}");

    let ctx = CudaContext::new(0).expect("create CUDA context");
    let kernels = LuxKernels::load(&ctx).expect("JIT-load Lux PTX kernels");
    let stream = kernels.context().create_stream().expect("create stream");

    // 1. k8v4 GPU quantize/dequantize vs CPU lux_math::k8v4
    let rows = 32usize;
    let dim = 64usize;
    let k_host = make_vec(rows * dim, 101);
    let v_host = make_vec(rows * dim, 202);
    let store = CudaK8V4Store::quantize_from_host(&kernels, &stream, &k_host, &v_host, rows, dim, 32)
        .expect("k8v4 GPU quantize");
    let k8v4_rep = store
        .verify_cpu_parity(&kernels, &stream, &k_host, &v_host)
        .expect("k8v4 parity");
    println!(
        "[lux-cuda] k8v4 parity: exact={} k_diff={:.2e} v_diff={:.2e} ratio={:.2}x",
        k8v4_rep.k_codes_exact_match && k8v4_rep.v_packed_exact_match,
        k8v4_rep.k_dequant_max_abs_diff,
        k8v4_rep.v_dequant_max_abs_diff,
        k8v4_rep.compression_ratio
    );
    assert!(k8v4_rep.k_dequant_max_abs_diff < 1e-3);
    assert!(k8v4_rep.v_dequant_max_abs_diff < 1e-3);

    // 2. P3 GQA-Folded attention GPU vs CPU lux_math::gqa_folded
    let bsz = 1usize;
    let h_kv = 2usize;
    let g = 4usize;
    let q_len = 2usize;
    let s_len = 16usize;
    let d = 32usize;
    let q = make_vec(bsz * h_kv * g * q_len * d, 303);
    let k = make_vec(bsz * h_kv * s_len * d, 404);
    let v = make_vec(bsz * h_kv * s_len * d, 505);
    let d_q = kernels.context().htod_copy(&q).unwrap();
    let d_k = kernels.context().htod_copy(&k).unwrap();
    let d_v = kernels.context().htod_copy(&v).unwrap();
    let mut d_out = kernels.context().alloc_zeros::<f32>(q.len()).unwrap();
    kernels
        .launch_gqa_folded_attention(
            &stream,
            &d_q,
            &d_k,
            &d_v,
            None,
            BiasMode::None,
            None,
            None,
            &mut d_out,
            bsz,
            h_kv * g,
            h_kv,
            q_len,
            s_len,
            d,
        )
        .expect("launch gqa_folded_attention");
    stream.synchronize().unwrap();
    let gpu_out = d_out.to_host_vec().unwrap();
    let cpu_out = gqa_folded_attention_f32(
        &q,
        &k,
        &v,
        None,
        None,
        None,
        bsz,
        h_kv * g,
        h_kv,
        q_len,
        s_len,
        d,
    )
    .expect("CPU gqa_folded");
    let gqa_max_diff = gpu_out
        .iter()
        .zip(cpu_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("[lux-cuda] GQA-Folded GPU vs CPU max_abs_diff={gqa_max_diff:.2e}");
    assert!(gqa_max_diff < 1e-4, "GQA diff too large: {gqa_max_diff}");

    // 3. v0.9 2-tier PhotonSemigroup Cumulant Attention + AABB + ExStrata parity
    let runner = CudaPhotonSemigroupRunner::new(kernels).expect("create runner");
    let n_blocks = 4usize;
    let block_c = 16usize;
    let k_blk = make_vec(bsz * h_kv * n_blocks * block_c * d, 606);
    let v_blk = make_vec(bsz * h_kv * n_blocks * block_c * d, 707);
    let summary = build_photon_block_summary(
        &k_blk,
        &v_blk,
        bsz,
        h_kv,
        n_blocks,
        block_c,
        d,
        false,
        SummaryPrecision::F32,
    )
    .expect("build summary");
    let n_raw = 8usize;
    let q_sg = make_vec(bsz * (h_kv * g) * q_len * d, 808);
    let k_raw = make_vec(bsz * h_kv * n_raw * d, 909);
    let v_raw = make_vec(bsz * h_kv * n_raw * d, 1010);
    let bg_excluded = vec![0u8; bsz * h_kv * n_blocks];
    let sg_rep = runner
        .verify_parity_and_exstrata(
            &q_sg,
            &k_raw,
            &v_raw,
            n_raw,
            &summary,
            &bg_excluded,
            h_kv * g,
            q_len,
            4.0,
            0.0,
            KernelBgMode::Cumulant,
        )
        .expect("semigroup parity");
    println!(
        "[lux-cuda] Semigroup parity: aabb_diff={:.2e} attn_diff={:.2e} exstrata_pass={}",
        sg_rep.aabb_score_max_abs_diff, sg_rep.attn_max_abs_diff, sg_rep.exstrata_gate.passed
    );
    assert!(sg_rep.aabb_score_max_abs_diff < 1e-4);
    assert!(sg_rep.attn_max_abs_diff < 1e-4);

    // 4. Dual-stream AsyncKVPrefetcher roundtrip on GPU
    let mut prefetcher = AsyncKVPrefetcher::new(runner.kernels().context()).unwrap();
    let payload_k = make_vec(128, 1111);
    let payload_v = make_vec(128, 1212);
    prefetcher.enqueue(0, &payload_k, &payload_v).unwrap();
    let got = prefetcher.consume(0).unwrap().expect("prefetched buffers");
    prefetcher.compute_stream().synchronize().unwrap();
    let got_k = got.k.to_host_vec().unwrap();
    assert_eq!(got_k, payload_k);
    println!("[lux-cuda] AsyncKVPrefetcher dual-stream H2D parity PASS!");
}
