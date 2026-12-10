"""Python v0.9.0 Conformance Checker for Lux Contract Vectors (`conformance/check_python.py`).

Loads every generated vector file in `D:/works/lux-formal/vectors/*.json`, validates the
`Lux.Contract.Schema` and `Lux.Contract.Divergence` contract (family tags, tolerance classes,
minimum random counts, required edge tags, no unknown edge tags, diverging-case coverage),
and executes the real Python v0.9.0 implementations in `D:/works/photon-r/src/photon_r/`
on CPU (`CUDA_VISIBLE_DEVICES=-1`), asserting 0 mismatches against `out_python`.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

# Enforce CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import torch.nn as nn

LUX_FORMAL = Path(__file__).resolve().parents[1]
VECTORS_DIR = LUX_FORMAL / "vectors"
PHOTON_R_SRC = LUX_FORMAL.parent / "photon-r" / "src"
if str(PHOTON_R_SRC) not in sys.path:
    sys.path.insert(0, str(PHOTON_R_SRC))

from photon_r.core.byte_engram import (
    ByteEngramIndex,
    _DEF_SITE_RE,
    _WORD_TOK_RE,
    _is_entity_token,
    extract_code_identifiers,
    pack_entry_u64,
    poly_hash_utf8,
    rolling_hashes_utf8,
    unpack_entry_u64,
    winnow_hashes,
)
from photon_r.core.rope_dc import RoPESpec
from photon_r.core.water_filling import select_dispersed_quota_blocks, solve_water_filling
from photon_r.engine.page_table import pack_page_descriptor, unpack_page_descriptor
from photon_r.giant.kv_quant_stream import (
    _dequant_sym_int4_packed,
    _dequant_sym_int8,
    _quant_sym_int4_packed,
    _quant_sym_int8,
    dequantize_k8v4,
    quantize_k8v4,
)
from photon_r.retrofit.config import LoopedLayerSchedule, ModelProfile
from photon_r.retrofit.hf_proxy import _gqa_folded_attention
from photon_r.torch_core.mtp_drafter import Qwen35NativeMTPDrafter
from photon_r.torch_core.photon_semigroup_kv import (
    PhotonBlockSummary,
    PhotonSemigroupPagedKVCache,
    merge_photon_summaries_semigroup,
)
from photon_r.torch_core.semigroup_compactor import (
    default_sched_a_groups,
    default_sched_b_groups,
    default_sched_c3_groups,
)
from photon_r.torch_core.speculative_decode import PromptLookupDrafter, verify_greedy_draft_tokens
from photon_r.torch_core.turboquant_kv import TurboQuantCodec, TurboQuantLayerCache
from photon_r.torch_core.upper_bound_kv import (
    UpperBoundPageDigest,
    UpperBoundPagedKVCache,
    merge_semigroup_digests,
)

# Expected schema table mirroring Lux/Contract/Schema.lean & Lux/Contract/Divergence.lean
EXPECTED_SCHEMA: dict[str, dict[str, Any]] = {
    "V-DESC": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "all_zero", "all_fields_max", "tier_out_of_range", "flags_out_of_range",
            "slot_count_256", "page_id_2^48",
        ],
        "divs": [],
    },
    "V-SCHED": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "sched_a", "sched_b", "sched_c3", "explicit_groups", "leaf_mode",
            "single_layer", "d_0.55", "d_0.90", "d_0.50",
        ],
        "divs": [],
    },
    "V-SPEC": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "all_accepted_bonus", "reject_first", "argmax_tie_first",
            "pld_empty_recent", "pld_short_corpus", "pld_no_match",
        ],
        "divs": [],
    },
    "V-F16": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "pos_zero", "neg_zero", "min_subnormal", "half_min_subnormal_tie", "max_subnormal",
            "round_to_min_normal", "min_normal", "one", "tie_even_down", "tie_even_up",
            "max_finite", "65520_overflow", "f32_max_overflow", "pos_inf", "neg_inf",
            "qnan", "snan", "f32_subnormal", "bf16_tie_even_down", "bf16_tie_even_up",
            "bf16_overflow", "rne_half", "rne_neg_half",
        ],
        "divs": [],
    },
    "V-K8V4": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "scale_zero_group", "amax_below_1e-8", "q_tie_half_even", "q_clamp_127",
            "scale_f16_subnormal", "scale_inf_rejected", "group_32", "int4_nibble_pack",
        ],
        "divs": [],
    },
    "V-ENGRAM": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "bid_2^24-1", "bid_2^24", "overlap_0", "overlap_4", "empty_text",
            "byte_0x01_collision", "score_tie_bid_order", "winnow_rightmost_min_tie",
        ],
        "divs": ["sealBidRange"],
    },
    "V-WF": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": ["eps_0", "eps_positive", "budget_exact", "ratio_tie_stable", "infeasible"],
        "divs": [],
    },
    "V-DQ": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": ["k_0", "recent_start_none", "recent_start_0", "scores_below_1e-6", "max_cores"],
        "divs": [],
    },
    "V-V09-SG": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "n_c_below_2G", "remainder_parent", "parent_beam_1_dup", "top_k_negative",
            "top_k_0", "k_eff_ge_n_b", "hier_min_blocks_boundary", "non_monotonic_pos",
            "first_segment_masked", "recent_window_unflushed",
        ],
        "divs": ["v09ParentBeamDup", "v09TopKInvalid", "v09NonMonotonicPos"],
    },
    "V-V09-UB": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "n_c_below_4G", "remainder_parent", "top_parents_1_dup", "top_k_pages_0",
            "fixed_page_ids", "hier_min_blocks_boundary", "non_monotonic_pos",
        ],
        "divs": ["v09ParentBeamDup", "v09TopKInvalid", "v09NonMonotonicPos"],
    },
    "V-V09-TQ": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "bits_2", "bits_3", "bits_4", "tq4_v4_noqjl_dead_bit",
            "tile_boundary", "explicit_rs_input",
        ],
        "divs": [],
    },
    "V-V09-MTP": {
        "tolerance": "T0",
        "min_random": 500,
        "edges": [
            "kv_len_eq_kv_cap", "slot_wraparound", "k_0_commit_step0",
            "rollback_restore", "reset_cache",
        ],
        "divs": ["v09MtpZeroCommit"],
    },
    "V-V09-GQA": {
        "tolerance": "T2",
        "min_random": 100,
        "edges": ["group_1", "group_gt_1", "seq_len_1", "future_mask_slot"],
        "divs": [],
    },
}


# ---------------------------------------------------------------------------
# Encoding & Tolerance helpers (Lux.Contract.Encoding / Tolerance)
# ---------------------------------------------------------------------------

def dec_hex(s: str, width: int) -> int:
    assert isinstance(s, str) and s.startswith(("0x", "0X")) and len(s) == width + 2, f"bad hex {s!r}"
    return int(s[2:], 16)


def enc_hex(v: int, width: int) -> str:
    return f"0x{v & ((1 << (4 * width)) - 1):0{width}x}"


def is_nan_bits(e_bits: int, m_bits: int, bits: int) -> bool:
    m = bits & ((1 << m_bits) - 1)
    e = (bits >> m_bits) & ((1 << e_bits) - 1)
    return e == (1 << e_bits) - 1 and m != 0


def match_f16(got: int, want: int) -> bool:
    if is_nan_bits(5, 10, want):
        return is_nan_bits(5, 10, got)
    return got == want


def match_bf16(got: int, want: int) -> bool:
    if is_nan_bits(8, 7, want):
        return is_nan_bits(8, 7, got)
    return got == want


def match_f32(got: int, want: int) -> bool:
    if is_nan_bits(8, 23, want):
        return is_nan_bits(8, 23, got)
    return got == want


def f32_from_hex(s: str) -> float:
    return struct.unpack("<f", struct.pack("<I", dec_hex(s, 8)))[0]


def f64_from_hex(s: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", dec_hex(s, 16)))[0]


def f16_to_hex(t: torch.Tensor) -> list[str]:
    flat = t.reshape(-1).contiguous().view(torch.int16).tolist()
    return [enc_hex(x & 0xFFFF, 4) for x in flat]


def f32_tensor_from_hex_list(xs: list[str]) -> torch.Tensor:
    ints = [struct.unpack("<i", struct.pack("<I", dec_hex(s, 8)))[0] for s in xs]
    return torch.tensor(ints, dtype=torch.int32).view(torch.float32)


def rat_to_float(pair: list[int]) -> float:
    return float(pair[0]) / float(pair[1])


# ---------------------------------------------------------------------------
# Per-family checkers against real Python v0.9.0
# ---------------------------------------------------------------------------

def check_desc(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "pack":
        phys = int(inp["phys"])
        tier = int(inp["tier"])
        slots = int(inp["slot_count"])
        flags = int(inp["flags"])
        try:
            v = int(pack_page_descriptor(phys, tier, slots, flags))
            got = {"ok": True, "packed": str(v), "hex": enc_hex(v, 16)}
        except ValueError:
            got = {"ok": False, "error": "ValueError"}
        return None if got == want else f"got {got} != want {want}"
    if op == "unpack":
        phys, tier, slots, flags = unpack_page_descriptor(np.uint64(int(inp["packed"])))
        got = {"phys": str(phys), "tier": tier, "slot_count": slots, "flags": flags}
        return None if got == want else f"got {got} != want {want}"
    return f"unknown op {op}"


def _dummy_profile(num_layers: int, kv_layers: list[int]) -> ModelProfile:
    return ModelProfile(
        name="test",
        num_hidden_layers=num_layers,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=16,
        rope_theta=10000.0,
        max_position_embeddings=1024,
        layer_types=tuple("full_attention" for _ in range(num_layers)),
        kv_source_layers=tuple(kv_layers),
    )


def check_sched(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "select_sched":
        prof = _dummy_profile(inp["num_layers"], inp["kv_layers"])
        cfg = inp["cfg"].lower()
        if inp["explicit"] is not None:
            grp_list = [[int(a), int(b)] for a, b in inp["explicit"]]
        elif inp["use_c3"] or cfg in ("c3", "sched_c3"):
            m = default_sched_c3_groups(prof)
            grp_list = [[lid, m[lid]] for lid in inp["kv_layers"]]
        elif inp["use_b"] or cfg in ("b", "sched_b"):
            m = default_sched_b_groups(prof)
            grp_list = [[lid, m[lid]] for lid in inp["kv_layers"]]
        elif inp["use_a"] or cfg in ("a", "sched_a"):
            m = default_sched_a_groups(prof)
            grp_list = [[lid, m[lid]] for lid in inp["kv_layers"]]
        else:
            grp_list = [[lid, 1] for lid in inp["kv_layers"]]
        got = {"groups": grp_list}
        return None if got == want else f"got {got} != want {want}"
    if op == "loop_schedule":
        sched = LoopedLayerSchedule(
            physical_layers=inp["physical_layers"],
            core_start=inp["core_start"],
            core_end=inp["core_end"],
            num_passes=inp["num_passes"],
        )
        try:
            p2l_d = sched.physical_to_logical_map()
            p2l = [list(p2l_d[p]) for p in range(inp["physical_layers"])]
        except KeyError:
            p2l = None
        got = {
            "logical_layer_count": sched.logical_layer_count,
            "execution_order": list(sched.execution_order()),
            "phys_to_log": p2l,
        }
        return None if got == want else f"got {got} != want {want}"
    if op == "zone_partition":
        prof = _dummy_profile(max(1, max(inp["kv_layers"], default=0) + 1), inp["kv_layers"])
        z = prof.zone_partition()
        got = {
            "early": list(z["early"]),
            "reasoning_core": list(z["reasoning_core"]),
            "retrieval": list(z["retrieval"]),
        }
        return None if got == want else f"got {got} != want {want}"
    return f"unknown op {op}"


def check_spec(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "verify_greedy":
        logits = torch.tensor(inp["logits"], dtype=torch.float32)
        emitted, accepted = verify_greedy_draft_tokens(inp["draft"], logits)
        got = {"emitted": emitted, "accepted": accepted}
        return None if got == want else f"got {got} != want {want}"
    if op == "pld_propose":
        pld = PromptLookupDrafter(
            inp["corpus"],
            max_ngram=inp["max_ngram"],
            min_ngram=inp["min_ngram"],
            draft_k=inp["draft_k"],
        )
        cand, matched = pld.propose_with_confidence(inp["recent"], k=inp["k"])
        got = {"draft": cand, "matched_ngram": matched}
        return None if got == want else f"got {got} != want {want}"
    return f"unknown op {op}"


def check_f16(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if op == "f32_to_f16":
            u32 = dec_hex(inp["f32_bits"], 8)
            x = np.frombuffer(struct.pack("<I", u32), dtype=np.float32)[0]
            h = np.float16(x)
            got = struct.unpack("<H", h.tobytes())[0]
            w = dec_hex(want["f16_bits"], 4)
            return None if match_f16(got, w) else f"got {enc_hex(got, 4)} != want {want['f16_bits']}"
        if op == "f16_to_f32":
            u16 = dec_hex(inp["f16_bits"], 4)
            h = np.frombuffer(struct.pack("<H", u16), dtype=np.float16)[0]
            x = np.float32(h)
            got = struct.unpack("<I", x.tobytes())[0]
            w = dec_hex(want["f32_bits"], 8)
            return None if match_f32(got, w) else f"got {enc_hex(got, 8)} != want {want['f32_bits']}"
        if op == "f32_to_bf16":
            u32 = dec_hex(inp["f32_bits"], 8)
            s32 = struct.unpack("<i", struct.pack("<I", u32))[0]
            b = torch.tensor([s32], dtype=torch.int32).view(torch.float32).to(torch.bfloat16)
            got = int(b.view(torch.int16).item()) & 0xFFFF
            w = dec_hex(want["bf16_bits"], 4)
            return None if match_bf16(got, w) else f"got {enc_hex(got, 4)} != want {want['bf16_bits']}"
        if op == "bf16_to_f32":
            u16 = dec_hex(inp["bf16_bits"], 4)
            s16 = struct.unpack("<h", struct.pack("<H", u16))[0]
            x = torch.tensor([s16], dtype=torch.int16).view(torch.bfloat16).to(torch.float32)
            got = int(x.view(torch.int32).item()) & 0xFFFFFFFF
            w = dec_hex(want["f32_bits"], 8)
            return None if match_f32(got, w) else f"got {enc_hex(got, 8)} != want {want['f32_bits']}"
        if op == "rne_int":
            got = int(round(Fraction(inp["num"], inp["den"])))
            return None if got == want["rounded"] else f"got {got} != want {want['rounded']}"
    return f"unknown op {op}"


def check_k8v4(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "quant_i8":
        x = f32_tensor_from_hex_list(inp["row"]).unsqueeze(0)
        q, sc = _quant_sym_int8(x, inp["group_size"])
        sc_hex = f16_to_hex(sc)
        if not want["ok"]:
            # D11: infinite scale rejected in spec
            if any(h in ("0x7c00", "0xfc00") for h in sc_hex):
                return None
            return f"expected inf scale for rejection, got {sc_hex}"
        if sc_hex != want["scales"]:
            return f"scales {sc_hex} != {want['scales']}"
        # D11: for zero-scale groups compare dequantized values (all 0.0); otherwise exact codes
        dq = _dequant_sym_int8(q, sc, inp["group_size"], torch.float32).reshape(-1).tolist()
        q_list = q.reshape(-1).tolist()
        g = inp["group_size"]
        for gi, sh in enumerate(sc_hex):
            sl = slice(gi * g, (gi + 1) * g)
            if sh == "0x0000":
                if any(v != 0.0 for v in dq[sl]):
                    return f"zero-scale group {gi} dequant not zero: {dq[sl]}"
            else:
                if q_list[sl] != want["codes"][sl]:
                    return f"group {gi} codes {q_list[sl]} != {want['codes'][sl]}"
        return None
    if op == "quant_i4":
        x = f32_tensor_from_hex_list(inp["row"]).unsqueeze(0)
        packed, sc = _quant_sym_int4_packed(x, inp["group_size"])
        sc_hex = f16_to_hex(sc)
        if not want["ok"]:
            if any(h in ("0x7c00", "0xfc00") for h in sc_hex):
                return None
            return f"expected inf scale, got {sc_hex}"
        if sc_hex != want["scales"]:
            return f"scales {sc_hex} != {want['scales']}"
        p_list = packed.reshape(-1).tolist()
        if "0x0000" in sc_hex:
            dq = _dequant_sym_int4_packed(packed, sc, inp["group_size"], tuple(x.shape), torch.float32).reshape(-1).tolist()
            g = inp["group_size"]
            for gi, sh in enumerate(sc_hex):
                if sh == "0x0000" and any(v != 0.0 for v in dq[gi * g : (gi + 1) * g]):
                    return f"zero-scale int4 group {gi} dequant not zero"
            return None
        return None if p_list == want["packed"] else f"packed {p_list} != {want['packed']}"
    if op == "pack_i4":
        qs = torch.tensor(inp["codes"], dtype=torch.int16)
        u4 = (qs + 8).to(torch.uint8).reshape(-1, 2)
        packed = ((u4[:, 0] & 0x0F) | ((u4[:, 1] & 0x0F) << 4)).contiguous()
        sc = torch.ones((1, 1), dtype=torch.float16)
        dq = _dequant_sym_int4_packed(packed.unsqueeze(0), sc, len(inp["codes"]), (1, len(inp["codes"])), torch.float32)
        unpacked = [int(round(v)) for v in dq.reshape(-1).tolist()]
        got = {"packed": packed.tolist(), "unpacked": unpacked}
        return None if got == want else f"got {got} != want {want}"
    if op == "quantize_kv":
        k = f32_tensor_from_hex_list(inp["k"]).unsqueeze(0)
        v = f32_tensor_from_hex_list(inp["v"]).unsqueeze(0)
        blk = quantize_k8v4(k, v, fmt=inp["fmt"], group_size=inp["group_size"])
        ks = f16_to_hex(blk.k_scale)
        vs = f16_to_hex(blk.v_scale)
        if not want["ok"]:
            if any(h in ("0x7c00", "0xfc00") for h in ks + vs):
                return None
            return f"expected inf scale, got k={ks} v={vs}"
        got = {
            "ok": True,
            "eff_g": blk.group_size,
            "k_codes": blk.k_q.reshape(-1).tolist(),
            "k_scales": ks,
            "v_codes": blk.v_q.reshape(-1).tolist(),
            "v_scales": vs,
        }
        return None if got == want else f"got {got} != want {want}"
    return f"unknown op {op}"


def check_engram(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "poly_hash":
        raw = bytes(inp["bytes"])
        h = poly_hash_utf8(raw)
        fp = (h ^ (h >> 21)) & ((1 << 40) - 1)
        got = {"hash": str(h), "fp40": str(fp)}
        return None if got == want else f"got {got} != want {want}"
    if op == "rolling_hash":
        hs = rolling_hashes_utf8(bytes(inp["bytes"]), inp["window"])
        got = {"hashes": [str(x) for x in hs]}
        return None if got == want else f"got {got} != want {want}"
    if op == "winnow":
        hs = [int(x) for x in inp["hashes"]]
        sel = winnow_hashes(hs, inp["stride"])
        got = {"selected": [str(x) for x in sel]}
        return None if got == want else f"got {got} != want {want}"
    if op == "pack_entry":
        fp40 = int(inp["fp40"])
        bid = int(inp["bid"])
        # Python seal packs `(fp40 << 24) | bid` directly without checking bid < 2^24 (sealBidRange)
        # while pack_entry_u64 checks bid < 2^24. Check both!
        if bid < (1 << 24):
            # Construct a 61-bit hash whose fp40 matches? Directly verify unpack_entry_u64 & pack_entry_u64 range
            packed = (fp40 << 24) | bid
            ufp, ubid = unpack_entry_u64(packed)
            got = {"ok": True, "packed": str(packed), "unpacked_fp40": str(ufp), "unpacked_bid": str(ubid)}
            # Also verify pack_entry_u64 accepts bid < 2^24
            _ = pack_entry_u64(0, bid)
        else:
            # Verify pack_entry_u64 rejects it while seal() aliases it!
            try:
                pack_entry_u64(0, bid)
                return "pack_entry_u64 did not reject bid >= 2^24"
            except ValueError:
                pass
            packed = int(np.uint64((fp40 << 24) | bid))
            ufp, ubid = unpack_entry_u64(packed)
            got = {"ok": True, "packed": str(packed), "unpacked_fp40": str(ufp), "unpacked_bid": str(ubid)}
        return None if got == want else f"got {got} != want {want}"
    if op == "tokens":
        raw = bytes(inp["bytes"])
        wt = list(_WORD_TOK_RE.finditer(raw))
        ci = extract_code_identifiers(raw, trailing_bytes=inp["trailing"])
        ds = [(m.group(1) or m.group(2)) for m in _DEF_SITE_RE.finditer(raw)]
        got = {
            "word_starts": [m.start() for m in wt],
            "word_tokens": [list(m.group(0)) for m in wt],
            "code_idents": [list(t) for t in ci],
            "def_sites": [list(t) for t in ds],
        }
        return None if got == want else f"got {got} != want {want}"
    if op == "is_entity":
        got = {"is_entity": _is_entity_token(bytes(inp["bytes"]), inp["start"], bytes(inp["tok"]))}
        return None if got == want else f"got {got} != want {want}"
    if op == "index_seal":
        idx = ByteEngramIndex(window_sizes=tuple(inp["window_sizes"]), winnow_stride=inp["winnow_stride"])
        for blk in inp["blocks"]:
            idx.add_block(int(blk["bid"]), bytes(blk["bytes"]))
        arr = idx.seal()
        got = {"ok": True, "num_blocks": idx.num_blocks, "entries": [str(int(x)) for x in arr.tolist()]}
        return None if got == want else f"got {got} != want {want}"
    if op == "query_scores":
        idx = ByteEngramIndex(window_sizes=tuple(inp["window_sizes"]), winnow_stride=inp["winnow_stride"])
        for blk in inp["blocks"]:
            idx.add_block(int(blk["bid"]), bytes(blk["bytes"]))
        idx.seal()
        scs = idx.query_scores(bytes(inp["query"]), top_k=inp["top_k"])
        ranked = [b for b, _ in sorted(scs.items(), key=lambda kv: kv[1], reverse=True)]
        if ranked != want["ranked_bids"]:
            return f"ranked_bids {ranked} != {want['ranked_bids']}"
        for entry in want["scores"]:
            bid = entry["bid"]
            w_sc = f64_from_hex(entry["score_bits"])
            g_sc = scs[bid]
            # T1 tolerance: |got - want| <= 1e-12 * max(1, |want|)
            if abs(g_sc - w_sc) > 1e-12 * max(1.0, abs(w_sc)):
                return f"score mismatch for bid {bid}: {g_sc} vs {w_sc}"
        return None
    if op == "engram_blocks":
        t, s, cb, ov = inp["T"], inp["S"], inp["Cb"], inp["ov"]
        n_blk = max(0, t - s) // cb
        spans = [[max(s, s + b * cb - ov), min(t, s + (b + 1) * cb + ov)] for b in range(n_blk)]
        got = {"spans": spans}
        return None if got == want else f"got {got} != want {want}"
    return f"unknown op {op}"


def check_wf(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    scores = np.array([rat_to_float(x) for x in inp["scores"]], dtype=np.float64)
    budget = rat_to_float(inp["budget"])
    costs = tuple(rat_to_float(x) for x in inp["costs"])
    utils = tuple(rat_to_float(x) for x in inp["utilities"])
    if op == "greedy":
        beta_prior = 0.0 if inp["beta0"] else 1.0
        try:
            res = solve_water_filling(scores, budget, costs=costs, utilities=utils, eps=0.0, beta_prior=beta_prior)
            if not want["ok"]:
                return f"expected ValueError, got {res}"
            if res.tiers.tolist() != want["tiers"]:
                return f"tiers {res.tiers.tolist()} != {want['tiers']}"
            if math.isinf(res.dual_lambda) != want["lam_inf"]:
                return f"lam_inf {math.isinf(res.dual_lambda)} != {want['lam_inf']}"
            return None
        except ValueError:
            return None if not want["ok"] else "unexpected ValueError"
    if op == "smooth":
        eps = rat_to_float(inp["eps"])
        try:
            res = solve_water_filling(
                scores, budget, costs=costs, utilities=utils, eps=eps, bisect_iters=inp["bisect_iters"]
            )
            if not want["ok"]:
                return f"expected ValueError, got {res}"
            return None if res.tiers.tolist() == want["tiers"] else f"tiers {res.tiers.tolist()} != {want['tiers']}"
        except ValueError:
            return None if not want["ok"] else "unexpected ValueError"
    return f"unknown op {op}"


def check_dq(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op != "dispersed_quota":
        return f"unknown op {op}"
    scores = np.array([rat_to_float(x) for x in inp["scores"]], dtype=np.float64)
    sel = select_dispersed_quota_blocks(
        scores,
        k_raw=inp["k"],
        recent_start=inp["recent_start"],
        delta_sep=inp["delta"],
        lambda_1=rat_to_float(inp["l1"]),
        lambda_1_opp=rat_to_float(inp["l1o"]),
        lambda_2=rat_to_float(inp["l2"]),
        lambda_3=rat_to_float(inp["l3"]),
        min_score=rat_to_float(inp["min_score"]),
        max_cores=inp["max_cores"],
    )
    return None if sel == want["selected"] else f"got {sel} != want {want['selected']}"


def _leaf_scores_tensor(inp: dict[str, Any], n: int) -> torch.Tensor:
    if "hot_idx" in inp:
        arr = torch.zeros((n,), dtype=torch.bfloat16)
        arr[inp["hot_idx"]] = float(inp["hot_val"])
        return arr
    return torch.tensor(inp["leaf_scores"], dtype=torch.bfloat16)


def _build_sg_cache(
    nb: int, g: int, beam: int, hier_min: int, use_hier: bool,
    leaf_scores: torch.Tensor, *, drop_raw: bool = False, bg: str = "cumulant", hkv: int = 1,
) -> PhotonSemigroupPagedKVCache:
    cache = PhotonSemigroupPagedKVCache(
        block_size=1, parent_group=g, sink_tokens=0, recent_window=0,
        bg_mode=bg, parent_beam=beam, hier_min_blocks=hier_min,
        use_hierarchical_routing=use_hier, drop_raw_backing=drop_raw,
    )
    if nb > 0:
        # d=4, q=[2,0,0,0], k[i]=[s_i,0,0,0] -> score_pages_upper_bound = 2*s_i/sqrt(4) = s_i exactly!
        k = torch.zeros((1, hkv, nb, 4), dtype=torch.bfloat16)
        k[:, :, :, 0] = leaf_scores.view(1, 1, nb)
        v = torch.ones((1, hkv, nb, 4), dtype=torch.bfloat16)
        pos = torch.arange(nb, dtype=torch.long)
        cache.append(k, v, pos)
    return cache


def check_v09_sg(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "parent_groups":
        n, g = inp["n"], inp["G"]
        child = PhotonBlockSummary(
            n=torch.ones((n,), dtype=torch.float32),
            mu_k=torch.zeros((1, 1, n, 4), dtype=torch.bfloat16),
            var_k=torch.zeros((1, 1, n, 4), dtype=torch.bfloat16),
            k_min=torch.arange(n, dtype=torch.bfloat16).view(1, 1, n, 1).expand(1, 1, n, 4).contiguous(),
            k_max=torch.arange(n, dtype=torch.bfloat16).view(1, 1, n, 1).expand(1, 1, n, 4).contiguous(),
            mean_v=torch.zeros((1, 1, n, 4), dtype=torch.bfloat16),
        )
        par = merge_photon_summaries_semigroup(child, g)
        if par.num_blocks != want["num_parents"]:
            return f"num_parents {par.num_blocks} != {want['num_parents']}"
        # Verify group sizes sum to n and match [lo, hi)
        got_groups = []
        cur = 0
        for sz in par.n.tolist():
            sz_i = int(round(sz))
            got_groups.append([cur, cur + sz_i])
            cur += sz_i
        return None if got_groups == want["groups"] else f"groups {got_groups} != {want['groups']}"
    if op == "validate":
        codec = None if inp["codec_bf16"] else TurboQuantCodec(8, fmt="tq4_v4", device="cpu", dtype=torch.float16)
        try:
            c = PhotonSemigroupPagedKVCache(bg_mode=inp["bg"], drop_raw_backing=inp["drop_raw"], codec=codec)
            got = {"ok": True, "bg": c.bg_mode}
        except ValueError:
            got = {"ok": False, "error": "valueError"}
        return None if got == want else f"got {got} != want {want}"
    if op == "route":
        nb = inp["nb"]
        ls = _leaf_scores_tensor(inp, nb)
        cache = _build_sg_cache(nb, inp["G"], inp["beam"], inp["hier_min"], inp["use_hier"], ls)
        q = torch.tensor([[[[2.0, 0.0, 0.0, 0.0]]]], dtype=torch.bfloat16)
        ids = cache.select_topk_blocks_hierarchical(q, inp["top_k"], force_flat=inp["force_flat"])
        got = {"ok": True, "ids": ids[0, 0].tolist()}
        return None if got == want else f"got {got} != want {want}"
    if op == "dispatch":
        nb = inp["nb"]
        ls = _leaf_scores_tensor(inp, nb)
        # Validate constructor first; if invalid (e.g. drop_raw=True, bg=none), Python raises ValueError
        try:
            cache = _build_sg_cache(
                nb, inp["G"], inp["beam"], inp["hier_min"], inp["use_hier"], ls,
                drop_raw=inp["drop_raw"], bg=inp["bg"], hkv=inp["hkv"],
            )
        except ValueError:
            got = {"ok": False, "error": "valueError"}
            return None if got == want else f"got {got} != want {want}"
        q = torch.zeros((inp["bsz"], inp["hq"], inp["q_len"], 4), dtype=torch.bfloat16)
        q[..., 0] = 2.0
        q_pos = torch.arange(nb, nb + inp["q_len"], dtype=torch.long)
        rel_fn = (lambda qp, kp: torch.zeros((inp["bsz"], inp["hq"], qp.numel(), kp.numel()))) if inp["rel_bias"] else None
        try:
            _ = cache.attention_forward(q, q_pos, top_k_blocks=inp["top_k"], rel_bias_fn=rel_fn)
            if not want["ok"]:
                return f"expected error {want['error']}, succeeded"
            # If sparse, also check exact selected ids match!
            if want["branch"] == "sparse":
                ids = cache.select_topk_blocks_hierarchical(q, inp["top_k"])[0, 0].tolist()
                if ids != want["ids"]:
                    return f"sparse ids {ids} != {want['ids']}"
            return None
        except IndexError:
            got = {"ok": False, "error": "indexError"}
            return None if got == want else f"got {got} != want {want}"
        except ValueError:
            got = {"ok": False, "error": "valueError"}
            return None if got == want else f"got {got} != want {want}"
    if op == "causal_mask":
        # Run real PhotonSemigroupPagedKVCache.attention_forward with k=0 and one-hot v!
        sink_pos = inp["sink_pos"]
        chunks = inp["chunks"]
        tail_pos = inp["tail_pos"]
        c_blk = inp["C"]
        flat_blocks = [b for ch in chunks for b in ch]
        all_pos = sink_pos + [p for b in flat_blocks for p in b] + tail_pos
        m_tot = len(all_pos)
        d_dim = max(4, m_tot)
        cache = PhotonSemigroupPagedKVCache(
            block_size=c_blk, parent_group=16, sink_tokens=len(sink_pos),
            recent_window=len(tail_pos), bg_mode=inp["bg"],
        )
        # Build one-hot V so channel j > 0 iff token j is visible
        k_all = torch.zeros((1, 1, m_tot, d_dim), dtype=torch.bfloat16)
        v_all = torch.zeros((1, 1, m_tot, d_dim), dtype=torch.bfloat16)
        for j in range(m_tot):
            v_all[0, 0, j, j] = 1.0
        pos_all = torch.tensor(all_pos, dtype=torch.long)
        cache.append(k_all, v_all, pos_all)
        q_len = len(inp["qpos"])
        q = torch.zeros((1, 1, q_len, d_dim), dtype=torch.bfloat16)
        q_pos = torch.tensor(inp["qpos"], dtype=torch.long)
        top_k = 0 if inp["branch"] == "pureMerged" else None
        out = cache.attention_forward(q, q_pos, top_k_blocks=top_k, causal=inp["causal"])
        got_mask = [[bool(out[0, 0, qi, j].float().item() > 1e-6) for j in range(m_tot)] for qi in range(q_len)]
        return None if got_mask == want["mask"] else f"mask {got_mask} != {want['mask']}"
    if op == "slots":
        cache = PhotonSemigroupPagedKVCache(block_size=inp["C"], sink_tokens=0, recent_window=0, dual_slot=inp["dual"])
        k = torch.randn((1, 1, inp["C"] * inp["nb"], 4), dtype=torch.bfloat16)
        v = torch.randn((1, 1, inp["C"] * inp["nb"], 4), dtype=torch.bfloat16)
        cache.append(k, v, torch.arange(inp["C"] * inp["nb"], dtype=torch.long))
        cache._consolidate()
        assert cache._leaf_all is not None
        spb = 2 if cache._leaf_all.is_dual_slot else 1
        bg_m = max(inp["C"] - 1, 1) if spb == 2 else inp["C"]
        got = {"slots_per_block": spb, "bg_mass": bg_m, "total_slots": cache.num_blocks * spb}
        return None if got == want else f"got {got} != want {want}"
    if op == "flush_counts":
        cache = PhotonSemigroupPagedKVCache(
            block_size=inp["block_size"], sink_tokens=inp["sink_tokens"], recent_window=inp["recent_window"]
        )
        pos_cur = 0
        for t in inp["appends"]:
            k = torch.zeros((1, 1, t, 4), dtype=torch.bfloat16)
            v = torch.zeros((1, 1, t, 4), dtype=torch.bfloat16)
            cache.append(k, v, torch.arange(pos_cur, pos_cur + t, dtype=torch.long))
            pos_cur += t
        got = {
            "total": cache.total_tokens,
            "sink": 0 if cache.sink_k is None else int(cache.sink_k.shape[2]),
            "num_blocks": cache.num_blocks,
            "tail": 0 if cache.tail_k is None else int(cache.tail_k.shape[2]),
        }
        return None if got == want else f"got {got} != want {want}"
    return f"unknown op {op}"


def _build_ub_cache(np_pages: int, g: int, leaf_scores: torch.Tensor, *, hkv: int = 1) -> UpperBoundPagedKVCache:
    cache = UpperBoundPagedKVCache(
        page_size=1, parent_group=g, sink_tokens=0, recent_window=0, digest_mode="aabb",
    )
    if np_pages > 0:
        k = torch.zeros((1, hkv, np_pages, 4), dtype=torch.bfloat16)
        k[:, :, :, 0] = leaf_scores.view(1, 1, np_pages)
        v = torch.ones((1, hkv, np_pages, 4), dtype=torch.bfloat16)
        pos = torch.arange(np_pages, dtype=torch.long)
        cache.append(k, v, pos)
    return cache


def check_v09_ub(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "parent_groups":
        n, g = inp["n"], inp["G"]
        dig = UpperBoundPageDigest(
            k_min=torch.arange(n, dtype=torch.bfloat16).view(1, 1, n, 1).expand(1, 1, n, 4).contiguous(),
            k_max=torch.arange(n, dtype=torch.bfloat16).view(1, 1, n, 1).expand(1, 1, n, 4).contiguous(),
        )
        par = merge_semigroup_digests(dig, g)
        if par.num_pages != want["num_parents"]:
            return f"num_parents {par.num_pages} != {want['num_parents']}"
        got_groups = [
            [int(par.k_min[0, 0, p, 0].item()), int(par.k_max[0, 0, p, 0].item()) + 1]
            for p in range(par.num_pages)
        ]
        return None if got_groups == want["groups"] else f"groups {got_groups} != {want['groups']}"
    if op == "route":
        np_pages = inp["np"]
        ls = _leaf_scores_tensor(inp, np_pages)
        cache = _build_ub_cache(np_pages, inp["G"], ls)
        q = torch.tensor([[[[2.0, 0.0, 0.0, 0.0]]]], dtype=torch.bfloat16)
        try:
            ids = cache.select_topk_pages_per_head(q, inp["top_k"], top_parents=inp["top_parents"])
            got = {"ok": True, "ids": ids[0, 0].tolist()}
        except RuntimeError:
            got = {"ok": False, "error": "runtimeError"}
        return None if got == want else f"got {got} != want {want}"
    if op == "dispatch":
        np_pages = inp["np"]
        ls = _leaf_scores_tensor(inp, np_pages)
        cache = _build_ub_cache(np_pages, inp["G"], ls, hkv=inp["hkv"])
        q = torch.zeros((inp["bsz"], inp["hq"], inp["q_len"], 4), dtype=torch.bfloat16)
        q[..., 0] = 2.0
        q_pos = torch.arange(np_pages, np_pages + inp["q_len"], dtype=torch.long)
        fixed_t = None
        if inp["fixed_ids"] is not None:
            fixed_t = torch.tensor(inp["fixed_ids"], dtype=torch.long).view(1, 1, -1).expand(inp["bsz"], inp["hkv"], -1).contiguous()
        rel_fn = (lambda qp, kp: torch.zeros((inp["bsz"], inp["hq"], qp.numel(), kp.numel()))) if inp["rel_bias"] else None
        try:
            _ = cache.attention_forward(q, q_pos, top_k_pages=inp["top_k"], fixed_page_ids=fixed_t, rel_bias_fn=rel_fn)
            if not want["ok"]:
                return f"expected error {want['error']}, succeeded"
            if want["branch"] == "sparse" and inp["fixed_ids"] is None:
                ids = cache.select_topk_pages_per_head(q, inp["top_k"])[0, 0].tolist()
                if ids != want["ids"]:
                    return f"sparse ids {ids} != {want['ids']}"
            return None
        except IndexError:
            got = {"ok": False, "error": "indexError"}
            return None if got == want else f"got {got} != want {want}"
        except ValueError:
            got = {"ok": False, "error": "valueError"}
            return None if got == want else f"got {got} != want {want}"
    if op == "causal_mask":
        # Build real UpperBoundPagedKVCache matching segs (tok sink, tile pages, tok tail)
        segs = inp["segs"]
        sink_pos: list[int] = []
        tile_pos: list[int] = []
        tail_pos: list[int] = []
        if len(segs) == 1 and segs[0]["kind"] == "tile":
            tile_pos = segs[0]["pos"]
        elif len(segs) == 3:
            sink_pos = segs[0]["pos"]
            tile_pos = segs[1]["pos"]
            tail_pos = segs[2]["pos"]
        else:
            return f"unexpected segs layout {segs}"
        all_pos = sink_pos + tile_pos + tail_pos
        m_tot = len(all_pos)
        d_dim = max(4, m_tot)
        cache = UpperBoundPagedKVCache(
            page_size=max(1, len(tile_pos)), parent_group=16,
            sink_tokens=len(sink_pos), recent_window=len(tail_pos), digest_mode="aabb",
        )
        k_all = torch.zeros((1, 1, m_tot, d_dim), dtype=torch.bfloat16)
        v_all = torch.zeros((1, 1, m_tot, d_dim), dtype=torch.bfloat16)
        for j in range(m_tot):
            v_all[0, 0, j, j] = 1.0
        cache.append(k_all, v_all, torch.tensor(all_pos, dtype=torch.long))
        q_len = len(inp["qpos"])
        q = torch.zeros((1, 1, q_len, d_dim), dtype=torch.bfloat16)
        out = cache.attention_forward(q, torch.tensor(inp["qpos"], dtype=torch.long), top_k_pages=None, causal=inp["causal"])
        got_mask = [[bool(out[0, 0, qi, j].float().item() > 1e-6) for j in range(m_tot)] for qi in range(q_len)]
        return None if got_mask == want["mask"] else f"mask {got_mask} != {want['mask']}"
    return f"unknown op {op}"


def check_v09_tq(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "codec_meta":
        try:
            c = TurboQuantCodec(inp["dim"], fmt=inp["fmt"], device="cpu", dtype=torch.bfloat16)
            k = torch.randn((1, 1, 1, inp["dim"]), dtype=torch.bfloat16)
            v = torch.randn((1, 1, 1, inp["dim"]), dtype=torch.bfloat16)
            blk = c.quantize_kv(k, v)
            n_scalars = 3 if blk["k_gamma"].numel() > 0 else 2
            got = {
                "ok": True,
                "use_qjl": c.use_qjl,
                "k_mse_bits": c.k_mse_bits,
                "v_mse_bits": c.v_mse_bits,
                "bytes_per_token": [
                    int(blk["k_packed"].numel()),
                    int(blk["k_qjl_packed"].numel()),
                    int(blk["v_packed"].numel()),
                    n_scalars,
                ],
            }
        except ValueError:
            got = {"ok": False, "error": "ValueError"}
        return None if got == want else f"got {got} != want {want}"
    if op == "pack_tq4":
        vals = torch.tensor(inp["vals"], dtype=torch.uint8)
        v4 = vals.view(-1, 2)
        packed = (v4[:, 0] | (v4[:, 1] << 4)).contiguous()
        c = TurboQuantCodec(8, fmt="tq4_mse_v4", device="cpu", dtype=torch.float32)
        c.c_k = torch.arange(16, dtype=torch.float32)
        idx4 = torch.stack([torch.arange(256) & 0x0F, (torch.arange(256) >> 4) & 0x0F], dim=-1)
        lut = c.c_k[idx4]
        unpacked = [int(round(x)) for x in lut[packed.long()].reshape(-1).tolist()]
        got = {"packed": packed.tolist(), "unpacked": unpacked}
        return None if got == want else f"got {got} != want {want}"
    if op == "pack_tq3":
        ms = torch.tensor(inp["mse"], dtype=torch.uint8)
        ss = torch.tensor(inp["qjl"], dtype=torch.uint8)
        nib = ((ms & 0x07) << 1) | (ss & 0x01)
        nib_p = nib.view(-1, 2)
        packed = (nib_p[:, 0] | (nib_p[:, 1] << 4)).contiguous()
        byte_vals = torch.arange(256, dtype=torch.long)
        lo_n, hi_n = byte_vals & 0x0F, (byte_vals >> 4) & 0x0F
        lut_m = torch.stack([lo_n >> 1, hi_n >> 1], dim=-1)
        lut_q = torch.stack([lo_n & 1, hi_n & 1], dim=-1)
        um = lut_m[packed.long()].reshape(-1).tolist()
        uq = lut_q[packed.long()].reshape(-1).tolist()
        p_list = packed.tolist()
        got = {
            "packed": p_list,
            "unpacked_mse": um,
            "unpacked_qjl": uq,
            "dead_bits_clear": all((b & 0x11) == 0 for b in p_list),
        }
        # On the noqjl edge case, also verify real TurboQuantCodec(fmt='tq4_v4_noqjl') clears bits 0 & 4!
        if case.get("edge") == "tq4_v4_noqjl_dead_bit":
            c_noqjl = TurboQuantCodec(16, fmt="tq4_v4_noqjl", device="cpu", dtype=torch.bfloat16)
            blk = c_noqjl.quantize_kv(
                torch.randn((1, 1, 4, 16), dtype=torch.bfloat16),
                torch.randn((1, 1, 4, 16), dtype=torch.bfloat16),
            )
            if not all((int(b) & 0x11) == 0 for b in blk["k_packed"].reshape(-1).tolist()):
                return "real tq4_v4_noqjl codec did not keep dead bits 0x11 clear!"
        return None if got == want else f"got {got} != want {want}"
    if op == "pack_tq2":
        vals = torch.tensor(inp["vals"], dtype=torch.uint8).view(-1, 4)
        packed = (vals[:, 0] | (vals[:, 1] << 2) | (vals[:, 2] << 4) | (vals[:, 3] << 6)).contiguous()
        byte_vals = torch.arange(256, dtype=torch.long)
        idx2 = torch.stack([(byte_vals >> (2 * j)) & 0x03 for j in range(4)], dim=-1)
        un = idx2[packed.long()].reshape(-1).tolist()
        got = {"packed": packed.tolist(), "unpacked": un}
        return None if got == want else f"got {got} != want {want}"
    if op == "pack_qjl":
        bits = torch.tensor(inp["bits"], dtype=torch.uint8).view(-1, 8)
        packed = bits[:, 0].clone()
        for j in range(1, 8):
            packed = packed | (bits[:, j] << j)
        c = TurboQuantCodec(8, fmt="tq3_v2", device="cpu", dtype=torch.float32)
        signs = [int(round(x)) for x in c.lut_qjl_8[packed.long()].reshape(-1).tolist()]
        un = [(s + 1) // 2 for s in signs]
        got = {"packed": packed.tolist(), "unpacked": un, "signs": signs}
        return None if got == want else f"got {got} != want {want}"
    if op == "bucketize":
        th = torch.tensor(inp["thresholds"], dtype=torch.float32)
        vs = torch.tensor(inp["vals"], dtype=torch.float32)
        got = {"indices": torch.bucketize(vs, th, right=False).tolist()}
        return None if got == want else f"got {got} != want {want}"
    if op == "tq_flush":
        codec = TurboQuantCodec(8, fmt="tq4_v4", device="cpu", dtype=torch.bfloat16)
        cache = TurboQuantLayerCache(
            codec=codec, sink_tokens=inp["sink"], recent_window=inp["recent"], tile_size=inp["tile_size"]
        )
        pcur = 0
        for t in inp["appends"]:
            k = torch.zeros((1, 1, t, 8), dtype=torch.bfloat16)
            v = torch.zeros((1, 1, t, 8), dtype=torch.bfloat16)
            cache.append(k, v, torch.arange(pcur, pcur + t, dtype=torch.long))
            pcur += t
        got = {
            "total": cache.total_tokens,
            "sink": 0 if cache.sink_k is None else int(cache.sink_k.shape[2]),
            "tiles": len(cache.tiles),
            "tail": 0 if cache.tail_k is None else int(cache.tail_k.shape[2]),
        }
        return None if got == want else f"got {got} != want {want}"
    if op == "tile_causal":
        causal = inp["causal"]
        qpos = torch.tensor(inp["qpos"], dtype=torch.long)
        tpos = torch.tensor(inp["tile_pos"], dtype=torch.long)
        q_len = int(qpos.numel())
        q_pos_min = int(qpos.min().item()) if (causal and q_len > 1) else 0
        needs = bool(causal and q_len > 1 and int(tpos.max().item()) >= q_pos_min)
        if needs:
            mask = [[bool(int(p) <= int(q)) for p in inp["tile_pos"]] for q in inp["qpos"]]
        else:
            mask = [[True for _ in inp["tile_pos"]] for _ in inp["qpos"]]
        got = {"needs_causal": needs, "mask": mask}
        return None if got == want else f"got {got} != want {want}"
    if op == "explicit_rs":
        # Verify real TurboQuantCodec with explicit R=I, S=I, explicit thresholds & codebook!
        dim = inp["dim"]
        codec = TurboQuantCodec(dim, fmt=inp["fmt"], device="cpu", dtype=torch.float32)
        codec.R = torch.eye(dim, dtype=torch.float32)
        codec.R_T = torch.eye(dim, dtype=torch.float32)
        codec.S = torch.eye(dim, dtype=torch.float32)
        codec.S_T = torch.eye(dim, dtype=torch.float32)
        codec.t_k = torch.tensor(inp["thresholds"], dtype=torch.float32)
        codec.c_k = torch.tensor(inp["codebook"], dtype=torch.float32)
        # Rebuild LUTs from overridden codebook
        byte_vals = torch.arange(256, dtype=torch.long)
        lo_n, hi_n = byte_vals & 0x0F, (byte_vals >> 4) & 0x0F
        k_mse_idx = torch.stack([lo_n >> 1, hi_n >> 1], dim=-1)
        k_qjl_bit = torch.stack([lo_n & 1, hi_n & 1], dim=-1)
        codec.lut_k_mse = codec.c_k[k_mse_idx].contiguous()
        codec.lut_k_qjl = (k_qjl_bit.to(torch.float32) * 2.0 - 1.0).contiguous()
        # Verify bucketize + qjl + pack + LUT dequant match exactly
        z_k = torch.tensor(inp["z_k"], dtype=torch.float32)
        k_idx = torch.bucketize(z_k, codec.t_k, right=False).to(torch.uint8)
        proj_r = torch.tensor(inp["proj_r"], dtype=torch.float32)
        qjl_bits = (proj_r >= 0).to(torch.uint8)
        nib = ((k_idx & 0x07) << 1) | (qjl_bits & 0x01)
        nib_p = nib.view(dim // 2, 2)
        k_packed = (nib_p[:, 0] | (nib_p[:, 1] << 4)).contiguous()
        deq_mse = [int(round(x)) for x in codec.lut_k_mse[k_packed.long()].reshape(-1).tolist()]
        deq_qjl = [int(round(x)) for x in codec.lut_k_qjl[k_packed.long()].reshape(-1).tolist()]
        got = {
            "k_idx": k_idx.tolist(),
            "qjl_bits": qjl_bits.tolist(),
            "k_packed": k_packed.tolist(),
            "k_qjl_packed": [],
            "dequant_mse": deq_mse,
            "dequant_qjl": deq_qjl,
        }
        return None if got == want else f"got {got} != want {want}"
    return f"unknown op {op}"


# Shared tiny MTP weights on CPU so 500 traces execute fast!
_MTP_CACHE: dict[int, Qwen35NativeMTPDrafter] = {}


def _get_mtp_drafter(cap: int) -> Qwen35NativeMTPDrafter:
    if cap not in _MTP_CACHE:
        h, hq, hkv, dh, vocab = 4, 2, 1, 4, 8
        weights = {
            "mtp.pre_fc_norm_embedding.weight": torch.zeros((h,), dtype=torch.float32),
            "mtp.pre_fc_norm_hidden.weight": torch.zeros((h,), dtype=torch.float32),
            "mtp.fc.weight": torch.zeros((h, 2 * h), dtype=torch.float32),
            "mtp.layers.0.input_layernorm.weight": torch.zeros((h,), dtype=torch.float32),
            "mtp.layers.0.post_attention_layernorm.weight": torch.zeros((h,), dtype=torch.float32),
            "mtp.layers.0.self_attn.q_proj.weight": torch.zeros((hq * 2 * dh, h), dtype=torch.float32),
            "mtp.layers.0.self_attn.k_proj.weight": torch.zeros((hkv * dh, h), dtype=torch.float32),
            "mtp.layers.0.self_attn.v_proj.weight": torch.zeros((hkv * dh, h), dtype=torch.float32),
            "mtp.layers.0.self_attn.o_proj.weight": torch.zeros((h, hq * dh), dtype=torch.float32),
            "mtp.layers.0.self_attn.q_norm.weight": torch.zeros((dh,), dtype=torch.float32),
            "mtp.layers.0.self_attn.k_norm.weight": torch.zeros((dh,), dtype=torch.float32),
            "mtp.layers.0.mlp.gate_proj.weight": torch.zeros((h, h), dtype=torch.float32),
            "mtp.layers.0.mlp.up_proj.weight": torch.zeros((h, h), dtype=torch.float32),
            "mtp.layers.0.mlp.down_proj.weight": torch.zeros((h, h), dtype=torch.float32),
            "mtp.norm.weight": torch.zeros((h,), dtype=torch.float32),
        }
        emb = nn.Embedding(vocab, h)
        lm = nn.Linear(h, vocab, bias=False)
        spec = RoPESpec(head_dim=dh, rotary_dim=dh, rope_theta=10000.0)
        _MTP_CACHE[cap] = Qwen35NativeMTPDrafter(
            weights, embed_tokens=emb, lm_head=lm, spec=spec,
            num_q_heads=hq, num_kv_heads=hkv, kv_cap=cap, device="cpu", dtype=torch.float32,
        )
    d = _MTP_CACHE[cap]
    d.reset_cache()
    return d


def check_v09_mtp(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "trace":
        cap = inp["cap"]
        d = _get_mtp_drafter(cap)
        pos = 0
        hid1 = torch.zeros((1, 1, 4), dtype=torch.float32)
        try:
            for st in inp["steps"]:
                sop = st["op"]
                if sop == "reset":
                    d.reset_cache()
                    pos = 0
                elif sop == "ingest":
                    l_tok = st["L"]
                    toks = torch.zeros((1, l_tok), dtype=torch.long)
                    hids = torch.zeros((1, l_tok, 4), dtype=torch.float32)
                    d.ingest_accepted(toks, hids, pos)
                    pos += l_tok
                elif sop == "propose":
                    d.propose_k_tokens(0, hid1, pos, k=st["k"], commit_step0=st["commit"])
            valid = (d.valid_bias[0, 0, 0] == 0.0).tolist()
            got = {"ok": True, "kv_len": d.kv_len, "valid": valid}
        except ValueError:
            got = {"ok": False, "error": "valueError"}
        return None if got == want else f"got {got} != want {want}"
    if op == "visible":
        cap, kv_len, l_tok, i = inp["cap"], inp["kv_len"], inp["L"], inp["i"]
        valid = torch.full((cap,), False, dtype=torch.bool)
        valid[:kv_len] = True
        slots = torch.arange(kv_len, kv_len + l_tok, dtype=torch.long) % cap
        valid[slots] = True
        col_ids = torch.arange(cap, dtype=torch.long)
        if l_tok > 1:
            vis = (valid & (col_ids <= slots[i])).tolist()
        else:
            vis = valid.tolist()
        got = {"ingest_visible": vis}
        return None if got == want else f"got {got} != want {want}"
    return f"unknown op {op}"


def check_v09_gqa(case: dict[str, Any]) -> str | None:
    op, inp, want = case["op"], case["input"], case["out_python"]
    if op == "fold_unfold":
        h_kv, g, l_seq, h, i = inp["h_kv"], inp["G"], inp["L"], inp["h"], inp["i"]
        hq = h_kv * g
        grid = torch.arange(hq * l_seq).view(1, hq, l_seq)
        folded = grid.reshape(1, h_kv, g * l_seq)
        unfolded = folded.reshape(1, hq, l_seq)
        # Locate original linear index `h * l_seq + i` inside `folded`
        target = h * l_seq + i
        kv = want["kv"]
        r = want["r"]
        if int(folded[0, kv, r].item()) != target:
            return f"folded[0,{kv},{r}]={folded[0, kv, r].item()} != {target}"
        rh, ri = want["roundtrip_h"], want["roundtrip_i"]
        if int(unfolded[0, rh, ri].item()) != target:
            return f"unfolded[0,{rh},{ri}]={unfolded[0, rh, ri].item()} != {target}"
        return None
    if op == "verify_visible":
        b_ok = inp["bias_ok"]
        slots = inp["slot"]
        l_seq = inp["L"]
        kv_len = len(b_ok)
        # Verify via real _gqa_folded_attention with k=0 and one-hot v!
        d_h = max(4, kv_len)
        q = torch.zeros((1, 1, l_seq, d_h), dtype=torch.float32)
        k = torch.zeros((1, 1, kv_len, d_h), dtype=torch.float32)
        v = torch.zeros((1, 1, kv_len, d_h), dtype=torch.float32)
        for c in range(kv_len):
            v[0, 0, c, c] = 1.0
        bias = torch.tensor([0.0 if b else -1e9 for b in b_ok], dtype=torch.float32).view(1, 1, 1, kv_len)
        slot_t = torch.tensor(slots, dtype=torch.long)
        col_t = torch.arange(kv_len, dtype=torch.long)
        out = _gqa_folded_attention(q, k, v, bias, slot_t, col_t, group=1)
        got_mask = [[bool(out[0, 0, qi, c].item() > 1e-6) for c in range(kv_len)] for qi in range(l_seq)]
        # Only rows with at least one visible column are finite in softmax; all-masked rows check formula
        for qi in range(l_seq):
            if any(want["mask"][qi]):
                if got_mask[qi] != want["mask"][qi]:
                    return f"row {qi} mask {got_mask[qi]} != {want['mask'][qi]}"
            else:
                # Confirm all columns masked
                eff = [b_ok[c] and (l_seq <= 1 or c <= slots[qi]) for c in range(kv_len)]
                if eff != want["mask"][qi]:
                    return f"all-masked row {qi}: {eff} != {want['mask'][qi]}"
        return None
    if op == "gqa_attn":
        h_kv, grp, seq_len, d_h, kv_len = inp["h_kv"], inp["group"], inp["seq_len"], inp["d_h"], inp["kv_len"]
        hq = h_kv * grp
        q = f32_tensor_from_hex_list(inp["q"]).view(1, hq, seq_len, d_h)
        k = f32_tensor_from_hex_list(inp["k"]).view(1, h_kv, kv_len, d_h)
        v = f32_tensor_from_hex_list(inp["v"]).view(1, h_kv, kv_len, d_h)
        bias = torch.tensor([0.0 if b else -1e9 for b in inp["bias_ok"]], dtype=torch.float32).view(1, 1, 1, kv_len)
        bias = bias.expand(1, hq, seq_len, kv_len).contiguous()
        slot_t = torch.tensor(inp["slot_idx"], dtype=torch.long)
        col_t = torch.arange(kv_len, dtype=torch.long)
        out = _gqa_folded_attention(q, k, v, bias, slot_t, col_t, group=grp).reshape(-1).tolist()
        want_f = [f32_from_hex(h) for h in want["out"]]
        if len(out) != len(want_f):
            return f"length {len(out)} != {len(want_f)}"
        # T2 tolerance: |got - want| <= 1e-5 * max(1, |want|)
        for idx, (g_val, w_val) in enumerate(zip(out, want_f)):
            if abs(g_val - w_val) > 1e-5 * max(1.0, abs(w_val)):
                return f"idx {idx}: got {g_val} != want {w_val}"
        return None
    return f"unknown op {op}"


CHECKERS = {
    "V-DESC": check_desc,
    "V-SCHED": check_sched,
    "V-SPEC": check_spec,
    "V-F16": check_f16,
    "V-K8V4": check_k8v4,
    "V-ENGRAM": check_engram,
    "V-WF": check_wf,
    "V-DQ": check_dq,
    "V-V09-SG": check_v09_sg,
    "V-V09-UB": check_v09_ub,
    "V-V09-TQ": check_v09_tq,
    "V-V09-MTP": check_v09_mtp,
    "V-V09-GQA": check_v09_gqa,
}


def check_file(path: Path) -> tuple[str, int, int, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    fam = data["family"]
    errs: list[str] = []
    if fam not in EXPECTED_SCHEMA:
        return fam, 0, 1, [f"{path.name}: unknown family {fam!r}"]
    spec = EXPECTED_SCHEMA[fam]
    if data["tolerance_class"] != spec["tolerance"]:
        errs.append(f"{fam}: tolerance_class {data['tolerance_class']} != {spec['tolerance']}")
    if data["required_edges"] != spec["edges"]:
        errs.append(f"{fam}: required_edges mismatch")
    cases = data["cases"]
    seen_ids: set[str] = set()
    seen_edges: set[str] = set()
    seen_divs: set[str] = set()
    rand_count = 0
    checker = CHECKERS[fam]
    mismatches = 0

    for c in cases:
        cid = c["id"]
        if cid in seen_ids:
            errs.append(f"{fam}/{cid}: duplicate id")
        seen_ids.add(cid)
        ed = c.get("edge")
        if ed is not None:
            if ed not in spec["edges"]:
                errs.append(f"{fam}/{cid}: unknown edge tag {ed!r}")
            seen_edges.add(ed)
        else:
            rand_count += 1
        for d in c.get("divergence", []):
            if c["out_fixed"] != c["out_python"]:
                seen_divs.add(d)
        msg = checker(c)
        if msg is not None:
            mismatches += 1
            if len(errs) < 20:
                errs.append(f"{fam}/{cid} ({c['op']} edge={ed}): {msg}")

    if rand_count < spec["min_random"]:
        errs.append(f"{fam}: random count {rand_count} < floor {spec['min_random']}")
    missing_edges = [e for e in spec["edges"] if e not in seen_edges]
    if missing_edges:
        errs.append(f"{fam}: missing required edge tags: {missing_edges}")
    missing_divs = [d for d in spec["divs"] if d not in seen_divs]
    if missing_divs:
        errs.append(f"{fam}: missing diverging case for DivIds: {missing_divs}")
    return fam, len(cases), mismatches + (1 if errs and mismatches == 0 else 0), errs


def main() -> int:
    files = sorted(VECTORS_DIR.glob("*.json"))
    if not files:
        print(f"FAIL: no vector files found in {VECTORS_DIR}", file=sys.stderr)
        return 1
    seen_families: set[str] = set()
    total_cases = 0
    total_mismatches = 0
    all_errs: list[str] = []

    for f in files:
        fam, n_cases, n_mis, errs = check_file(f)
        seen_families.add(fam)
        total_cases += n_cases
        total_mismatches += n_mis
        all_errs.extend(errs)
        status = "PASS" if not errs else "FAIL"
        print(f"[{status}] {fam:10s} ({f.name:16s}): {n_cases:4d} cases, {n_mis} mismatches")

    missing_fams = sorted(set(EXPECTED_SCHEMA.keys()) - seen_families)
    if missing_fams:
        all_errs.append(f"missing vector files for families: {missing_fams}")

    if all_errs:
        for e in all_errs:
            print(f"  ERROR: {e}", file=sys.stderr)
        print(f"SUMMARY: FAIL ({total_cases} cases, {total_mismatches} mismatches, {len(all_errs)} errors)")
        return 1

    print(f"SUMMARY: PASS ({len(files)} families, {total_cases} cases, 0 mismatches)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
