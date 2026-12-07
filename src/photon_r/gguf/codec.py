"""Zero-dependency GGUF v2/v3 binary reader & writer for PHOTON-R sidecars and updated GGUFs.

Capabilities:
- Instant (< 5 ms) header + KV metadata + tensor directory parsing for ANY GGUF v2/v3 file
  (including multi-hundred-GB sharded GGUFs like DeepSeek-V4.1-Flash Mix-256G).
- Writes standard 32-byte-aligned GGUF v3 files for:
  1. `write_photon_sidecar_gguf`: Tiny FP32 `.photon-r.gguf` sidecar (0.5-20 MB) referencing base GGUF.
  2. `write_updated_gguf`: Self-contained updated `.gguf` preserving all original quantized weight
     bytes verbatim while embedding `photon_r.*` metadata and FP32 PHOTON-R adapter tensors!
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32
_SPLIT_GGUF_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)

# GGUF value type codes (spec v3)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor type codes (subset needed for FP32/FP16/BF16 adapter writes)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

_SCALAR_STRUCT: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]  # GGML order (innermost dim first)
    ggml_type: int
    offset: int  # Byte offset relative to start of tensor data section


@dataclass(frozen=True)
class GGUFHeader:
    path: Path
    version: int
    tensor_count: int
    kv_count: int
    metadata: dict[str, Any]
    tensors: tuple[GGUFTensorInfo, ...]
    data_offset: int
    alignment: int

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", "unknown"))

    def has_embedded_photon(self) -> bool:
        return bool(self.metadata.get("photon_r.enabled", False))


@dataclass(frozen=True)
class GGUFShardInfo:
    """Header summary for a single shard in a single-file or multi-shard GGUF set."""

    index: int  # 0-based shard index (`split.no`)
    path: Path
    file_size: int
    tensor_count: int
    data_offset: int
    alignment: int


@dataclass(frozen=True)
class GGUFTensorLocation:
    """Exact shard & byte location of a tensor inside a sharded GGUF model."""

    shard_index: int
    shard_path: Path
    info: GGUFTensorInfo
    absolute_offset: int


@dataclass(frozen=True)
class ShardedGGUFIndex:
    """Unified zero-copy index spanning ALL shards of a split GGUF (or a single GGUF)."""

    primary_path: Path
    primary_header: GGUFHeader
    split_count: int
    shards: tuple[GGUFShardInfo, ...]
    missing_indices: tuple[int, ...]
    total_bytes: int
    total_tensors: int
    expected_total_tensors: int | None
    tensor_map: dict[str, GGUFTensorLocation]

    @property
    def is_sharded(self) -> bool:
        return self.split_count > 1

    @property
    def complete(self) -> bool:
        if len(self.missing_indices) > 0 or len(self.shards) != self.split_count:
            return False
        if self.expected_total_tensors is not None and self.total_tensors != self.expected_total_tensors:
            return False
        return True

    def read_tensor_raw(self, name: str, nbytes: int) -> bytes:
        """Read `nbytes` of raw tensor payload directly from the owning shard (zero full-file load)."""
        loc = self.tensor_map[name]
        with loc.shard_path.open("rb") as f:
            f.seek(loc.absolute_offset, io.SEEK_SET)
            return _read_exact(f, int(nbytes))


def resolve_gguf_shards(
    path: str | Path,
    *,
    require_complete: bool = False,
) -> tuple[Path, tuple[Path, ...], int, tuple[int, ...]]:
    """Resolve a single GGUF, ANY shard (`*-0000k-of-0000N.gguf`), or a shard directory to `(primary, shards, split_count, missing_indices)`.

    Always normalizes `primary` to shard 1 (`00001-of-NNNNN.gguf`) so architecture & tokenizer
    metadata are read accurately even when a caller passes shard 3 or the parent directory!
    """
    p = Path(path)
    if p.is_dir():
        candidates = sorted(
            f for f in p.glob("*.gguf") if not f.name.lower().endswith(".photon-r.gguf")
        )
        if not candidates:
            raise FileNotFoundError(f"No .gguf files found in directory: {p}")
        split_cands = [f for f in candidates if _SPLIT_GGUF_RE.match(f.name)]
        if split_cands:
            # Prefer shard 00001 of the first split group in the directory
            first_match = _SPLIT_GGUF_RE.match(split_cands[0].name)
            assert first_match is not None
            prefix = first_match.group("prefix")
            total = int(first_match.group("total"))
            p = p / f"{prefix}-00001-of-{total:05d}.gguf"
            if not p.exists():
                p = split_cands[0]
        else:
            p = candidates[0]

    if not p.exists():
        raise FileNotFoundError(f"GGUF path does not exist: {p}")

    m = _SPLIT_GGUF_RE.match(p.name)
    if m is None:
        hdr = read_gguf_header(p, read_tensors=False)
        split_cnt = int(hdr.metadata.get("split.count", 1) or 1)
        return p, (p,), max(1, split_cnt), ()

    prefix = m.group("prefix")
    fn_total = int(m.group("total"))
    parent = p.parent
    expected_paths = [parent / f"{prefix}-{i:05d}-of-{fn_total:05d}.gguf" for i in range(1, fn_total + 1)]
    present = tuple(ep for ep in expected_paths if ep.exists())
    missing = tuple(i for i, ep in enumerate(expected_paths) if not ep.exists())

    primary = expected_paths[0]
    if not primary.exists():
        if require_complete:
            raise FileNotFoundError(
                f"Primary GGUF shard 00001 missing: {primary} (missing indices={missing})"
            )
        primary = present[0]

    # Cross-check split.count declared inside shard 1's header
    hdr1 = read_gguf_header(primary, read_tensors=False)
    hdr_total = int(hdr1.metadata.get("split.count", fn_total) or fn_total)
    split_cnt = max(fn_total, hdr_total)
    if split_cnt > fn_total:
        extra_missing = tuple(range(fn_total, split_cnt))
        missing = missing + extra_missing

    if require_complete and missing:
        missing_names = [f"{prefix}-{i + 1:05d}-of-{split_cnt:05d}.gguf" for i in missing]
        raise FileNotFoundError(
            f"Incomplete sharded GGUF set ({len(present)}/{split_cnt} present); missing: {', '.join(missing_names)}"
        )
    return primary, present, split_cnt, missing


def read_sharded_gguf_index(
    path: str | Path,
    *,
    read_tensors: bool = False,
    require_complete: bool = False,
) -> ShardedGGUFIndex:
    """Build a unified `ShardedGGUFIndex` across all shards of a split GGUF (or single GGUF) in milliseconds."""
    primary, shard_paths, split_cnt, missing = resolve_gguf_shards(path, require_complete=require_complete)
    primary_hdr = read_gguf_header(primary, read_tensors=read_tensors)

    shards: list[GGUFShardInfo] = []
    tensor_map: dict[str, GGUFTensorLocation] = {}
    total_bytes = 0
    total_tensors = 0

    for sp in shard_paths:
        hdr = primary_hdr if sp == primary else read_gguf_header(sp, read_tensors=read_tensors)
        m = _SPLIT_GGUF_RE.match(sp.name)
        s_idx = int(hdr.metadata.get("split.no", (int(m.group("idx")) - 1) if m else len(shards)))
        fsize = int(sp.stat().st_size)
        shards.append(
            GGUFShardInfo(
                index=s_idx,
                path=sp,
                file_size=fsize,
                tensor_count=hdr.tensor_count,
                data_offset=hdr.data_offset,
                alignment=hdr.alignment,
            )
        )
        total_bytes += fsize
        total_tensors += hdr.tensor_count
        if read_tensors:
            for t in hdr.tensors:
                tensor_map[t.name] = GGUFTensorLocation(
                    shard_index=s_idx,
                    shard_path=sp,
                    info=t,
                    absolute_offset=hdr.data_offset + t.offset,
                )

    shards.sort(key=lambda s: s.index)
    exp_tensors_raw = primary_hdr.metadata.get("split.tensors.count", None)
    exp_tensors = int(exp_tensors_raw) if exp_tensors_raw is not None else None
    return ShardedGGUFIndex(
        primary_path=primary,
        primary_header=primary_hdr,
        split_count=split_cnt,
        shards=tuple(shards),
        missing_indices=missing,
        total_bytes=total_bytes,
        total_tensors=total_tensors,
        expected_total_tensors=exp_tensors,
        tensor_map=tensor_map,
    )


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF while reading {n} bytes from GGUF")
    return buf


def _read_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_or_read_value(f: BinaryIO, vtype: int, *, max_array_elems: int = 2048) -> Any:
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    if vtype in _SCALAR_STRUCT:
        fmt, sz = _SCALAR_STRUCT[vtype]
        return struct.unpack(fmt, _read_exact(f, sz))[0]
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        # Avoid allocating huge tokenizer vocab string arrays (128K-262K entries) during fast header scan
        if count > max_array_elems:
            if elem_type in _SCALAR_STRUCT:
                _, sz = _SCALAR_STRUCT[elem_type]
                f.seek(count * sz, io.SEEK_CUR)
            elif elem_type == GGUF_TYPE_STRING:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                    f.seek(slen, io.SEEK_CUR)
            else:
                for _ in range(count):
                    _skip_or_read_value(f, elem_type, max_array_elems=max_array_elems)
            return f"<array[{count}] type={elem_type}>"
        return [_skip_or_read_value(f, elem_type, max_array_elems=max_array_elems) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def read_gguf_header(path: str | Path, *, read_tensors: bool = True) -> GGUFHeader:
    """Parse GGUF v2/v3 header, KV metadata, and tensor directory in milliseconds without loading weights."""
    p = Path(path)
    with p.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}): {p}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {p}")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            metadata[key] = _skip_or_read_value(f, vtype)

        tensors: list[GGUFTensorInfo] = []
        if read_tensors:
            for _ in range(tensor_count):
                name = _read_string(f)
                (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
                dims = struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))
                ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
                tensors.append(GGUFTensorInfo(name=name, dims=tuple(dims), ggml_type=ggml_type, offset=offset))

        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        pos = f.tell()
        rem = pos % alignment
        data_offset = pos if rem == 0 else (pos + alignment - rem)

    return GGUFHeader(
        path=p,
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        metadata=metadata,
        tensors=tuple(tensors),
        data_offset=data_offset,
        alignment=alignment,
    )


def _write_string(f: BinaryIO, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _write_kv(f: BinaryIO, key: str, value: Any) -> None:
    _write_string(f, key)
    if isinstance(value, bool):
        f.write(struct.pack("<I?", GGUF_TYPE_BOOL, value))
    elif isinstance(value, int):
        if value >= 0:
            f.write(struct.pack("<IQ", GGUF_TYPE_UINT64, value))
        else:
            f.write(struct.pack("<Iq", GGUF_TYPE_INT64, value))
    elif isinstance(value, float):
        f.write(struct.pack("<If", GGUF_TYPE_FLOAT32, value))
    elif isinstance(value, str):
        f.write(struct.pack("<I", GGUF_TYPE_STRING))
        _write_string(f, value)
    elif isinstance(value, (list, tuple)):
        if len(value) == 0:
            f.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT32, 0))
        elif all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            f.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(value)))
            for x in value:
                f.write(struct.pack("<i", int(x)))
        elif all(isinstance(x, float) for x in value):
            f.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, len(value)))
            for x in value:
                f.write(struct.pack("<f", float(x)))
        else:
            f.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(value)))
            for x in value:
                _write_string(f, str(x))
    else:
        raise TypeError(f"Unsupported GGUF KV value type for '{key}': {type(value)}")


def _pad_to_alignment(f: BinaryIO, alignment: int) -> None:
    pos = f.tell()
    rem = pos % alignment
    if rem != 0:
        f.write(b"\x00" * (alignment - rem))


def write_photon_sidecar_gguf(
    out_path: str | Path,
    *,
    metadata: dict[str, Any],
    tensors_f32: dict[str, np.ndarray],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """Write a standard GGUF v3 PHOTON-R sidecar (`.photon-r.gguf`) storing FP32 adapter tensors."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    full_meta = {
        "general.architecture": "photon_r_adapter",
        "general.alignment": alignment,
        "photon_r.enabled": True,
        "photon_r.format_version": 2,
        **metadata,
    }

    ordered_names = sorted(tensors_f32.keys())
    arrays = [np.ascontiguousarray(tensors_f32[n], dtype=np.float32) for n in ordered_names]

    # Compute aligned offsets relative to data section start
    offsets: list[int] = []
    cur = 0
    for arr in arrays:
        offsets.append(cur)
        cur += arr.nbytes
        rem = cur % alignment
        if rem != 0:
            cur += alignment - rem

    with out.open("wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", 3, len(ordered_names), len(full_meta)))
        for k, v in full_meta.items():
            _write_kv(f, k, v)
        for name, arr, off in zip(ordered_names, arrays, offsets):
            _write_string(f, name)
            # GGML dims order: reversed from numpy/PyTorch C-order
            ggml_dims = tuple(reversed(arr.shape))
            f.write(struct.pack("<I", len(ggml_dims)))
            for d in ggml_dims:
                f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<IQ", GGML_TYPE_F32, off))
        _pad_to_alignment(f, alignment)
        for arr in arrays:
            f.write(arr.tobytes())
            _pad_to_alignment(f, alignment)
    return out


def read_photon_sidecar_tensors(path: str | Path) -> tuple[GGUFHeader, dict[str, np.ndarray]]:
    """Load FP32 PHOTON-R tensors back from a `.photon-r.gguf` or updated `.gguf` file."""
    hdr = read_gguf_header(path, read_tensors=True)
    out: dict[str, np.ndarray] = {}
    with Path(path).open("rb") as f:
        for t in hdr.tensors:
            if not t.name.startswith("photon."):
                continue
            if t.ggml_type != GGML_TYPE_F32:
                continue
            np_shape = tuple(reversed(t.dims))
            n_elems = int(np.prod(np_shape))
            f.seek(hdr.data_offset + t.offset, io.SEEK_SET)
            raw = _read_exact(f, n_elems * 4)
            out[t.name] = np.frombuffer(raw, dtype=np.float32).reshape(np_shape).copy()
    return hdr, out


def write_updated_gguf(
    base_gguf_path: str | Path,
    out_gguf_path: str | Path,
    *,
    photon_metadata: dict[str, Any],
    photon_tensors_f32: dict[str, np.ndarray],
) -> Path:
    """Create a self-contained updated GGUF v3 preserving ALL original base weights bit-for-bit
    while embedding `photon_r.*` metadata and `photon.*` FP32 adapter tensors.

    When `base_gguf_path` points to a sharded GGUF (directory or any shard `0000k-of-0000N`),
    automatically targets shard 1 (`00001-of-0000N`) so shards 2..N stay untouched zero-copy!
    """
    primary, _, split_cnt, _ = resolve_gguf_shards(base_gguf_path, require_complete=False)
    src = Path(primary)
    dst = Path(out_gguf_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    hdr = read_gguf_header(src, read_tensors=True)
    alignment = hdr.alignment

    # Re-read raw metadata section verbatim? Safer: filter out skipped huge arrays -> copy raw KV bytes
    # directly from base file and append new photon_r.* KV entries!
    with src.open("rb") as f_in:
        _read_exact(f_in, 24)
        kv_start = f_in.tell()
        for _ in range(hdr.kv_count):
            _read_string(f_in)
            (vtype,) = struct.unpack("<I", _read_exact(f_in, 4))
            _skip_or_read_value(f_in, vtype, max_array_elems=0)
        kv_end = f_in.tell()
        f_in.seek(kv_start)
        raw_base_kv_bytes = _read_exact(f_in, kv_end - kv_start)

        tensor_dir_start = kv_end
        for _ in range(hdr.tensor_count):
            _read_string(f_in)
            (n_dims,) = struct.unpack("<I", _read_exact(f_in, 4))
            f_in.seek(8 * n_dims + 12, io.SEEK_CUR)
        tensor_dir_end = f_in.tell()
        f_in.seek(tensor_dir_start)
        raw_base_tensor_dir = _read_exact(f_in, tensor_dir_end - tensor_dir_start)

        f_in.seek(0, io.SEEK_END)
        base_file_size = f_in.tell()
        base_data_size = base_file_size - hdr.data_offset

    # Align start of appended photon tensors right after base data section
    pad_after_base = (alignment - (base_data_size % alignment)) % alignment
    append_base_offset = base_data_size + pad_after_base

    added_meta = {
        "photon_r.enabled": True,
        "photon_r.format_version": 2,
        **({"photon_r.split_count": int(split_cnt), "photon_r.embedded_shard_no": 0} if split_cnt > 1 else {}),
        **photon_metadata,
    }
    ordered_names = sorted(photon_tensors_f32.keys())
    arrays = [np.ascontiguousarray(photon_tensors_f32[n], dtype=np.float32) for n in ordered_names]

    photon_offsets: list[int] = []
    cur = append_base_offset
    for arr in arrays:
        photon_offsets.append(cur)
        cur += arr.nbytes
        rem = cur % alignment
        if rem != 0:
            cur += alignment - rem

    new_tensor_count = hdr.tensor_count + len(ordered_names)
    new_kv_count = hdr.kv_count + len(added_meta)

    with dst.open("wb") as f_out, src.open("rb") as f_in:
        f_out.write(GGUF_MAGIC)
        f_out.write(struct.pack("<IQQ", hdr.version, new_tensor_count, new_kv_count))
        f_out.write(raw_base_kv_bytes)
        for k, v in added_meta.items():
            _write_kv(f_out, k, v)
        f_out.write(raw_base_tensor_dir)
        for name, arr, off in zip(ordered_names, arrays, photon_offsets):
            _write_string(f_out, name)
            ggml_dims = tuple(reversed(arr.shape))
            f_out.write(struct.pack("<I", len(ggml_dims)))
            for d in ggml_dims:
                f_out.write(struct.pack("<Q", int(d)))
            f_out.write(struct.pack("<IQ", GGML_TYPE_F32, off))
        _pad_to_alignment(f_out, alignment)

        # Stream original base weight bytes verbatim in 16 MB chunks (zero RAM spike!)
        f_in.seek(hdr.data_offset)
        remaining = base_data_size
        chunk_sz = 16 * 1024 * 1024
        while remaining > 0:
            buf = f_in.read(min(chunk_sz, remaining))
            if not buf:
                break
            f_out.write(buf)
            remaining -= len(buf)
        if pad_after_base > 0:
            f_out.write(b"\x00" * pad_after_base)

        for arr in arrays:
            f_out.write(arr.tobytes())
            _pad_to_alignment(f_out, alignment)

    return dst
