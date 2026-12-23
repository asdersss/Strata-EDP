"""EDP snapshot bytes for Qwen4-35B-A3B. Same layout as include/strata/q4lite/q4_edp_format.hpp.

The blob is the state after the prompt has been read and before the first answer token is fed.
A TCP frame around the blob lives in edp_wire.py. This module does not talk to a GPU.
"""

from __future__ import annotations

import struct
import zlib

MAGIC = b"EDP1"
MODEL = b"Q4A3"
MODEL_DS41 = b"DS41"
VERSION = 1
HEADER_BYTES = 64
FLAG_ELASTIC = 1
# DeepSeek-V4.1 cell_format: fp16=0, fp8=1 (not the Qwen AttnKvFormat numbering).
DS41_KV_ID = {"fp16": 0, "fp8": 1}
DS41_KV_NAME = {num: name for name, num in DS41_KV_ID.items()}

KIND_GDN_S = 1
KIND_GDN_HIST = 2
KIND_ATTN_KV = 3
KIND_IX_TAIL = 4
KIND_IX_DEAD = 5
KIND_IX_POOLED = 6
KIND_IX_BLOCK = 7
KIND_PLE_HIST = 8
KIND_SEAL_AUX = 9
KIND_IX_I8 = 10
KIND_IX_ENV = 11
# Optional, after the target cache. A blob without them is unchanged. Version stays 1.
KIND_MTP_PRIME = 12
KIND_MTP_KV = 13
KIND_MTP_IX = 14
KIND_DF2_KV = 15
KIND_DF2_META = 16
# Optional, one per attention layer, only when kv_format is nvfp4. Version stays 1.
KIND_NVFP4_GS = 17
# DeepSeek DS41 optional DSpark sections (after KV). Version stays 1.
DS41_KIND_DSPARK_META = 3
DS41_KIND_DSPARK_RING = 4
DS41_DSPARK_STAGES = 3
DS41_DSPARK_WINDOW_SLOTS = 136
DS41_DSPARK_LATENT = 512
DS41_DSPARK_META_HEAD = 20
NVFP4_GS_BYTES = 8
MTP_LAYER = -2
MTP_PRIME_BYTES = 72
# kEdpMtpIx aux 7: the same two fp32 scales on the MTP attention layer.
MTP_IX_NVFP4 = 7

KV_NAME = {0: "fp16", 1: "int8", 2: "fp8", 3: "k8v4", 4: "q4_0", 5: "seal4", 6: "seal2", 7: "nvfp4"}
KV_ID = {name: num for num, name in KV_NAME.items()}

# q4_qsa_two_pass.cuh, locked by static_assert in q4_attn.cu
_IX_I8_BLOCK = 132
_IX_ENV_BLOCK = 260
_IX_SB_BLOCKS = 16
_SEAL_BLOCK_TOKS = 16
_SEAL4_BLOCK = 1136
_SEAL2_BLOCK = 624


class EdpError(ValueError):
    pass


def crc32(data: bytes) -> int:
    """IEEE CRC-32. The same value as edp_crc32 in include/strata/q4lite/q4_edp_format.hpp."""
    return zlib.crc32(data) & 0xFFFFFFFF


def pack_mtp_prime(k: int, live: int, drafts: list[int], conf: list[float] | None = None) -> bytes:
    """72-byte MTP prime record: K, live positions, eight draft ids, eight confidences."""
    ids = (list(drafts) + [0] * 8)[:8]
    probs = (list(conf) + [1.0] * 8)[:8] if conf is not None else [1.0] * 8
    return struct.pack("<HH i 8i 8f", int(k), 0, int(live), *[int(x) for x in ids], *[float(x) for x in probs])


def pack_ds41_dspark_meta(spec: int, ring_pos: list[int], window: int = 0) -> bytes:
    """DS41 DSpark meta: spec, geometry, window id, then ring_pos[window_slots]."""
    slots = DS41_DSPARK_WINDOW_SLOTS
    if len(ring_pos) != slots:
        raise EdpError("DSpark ring_pos length does not match the window")
    head = struct.pack(
        "<HHHHHH i I",
        int(spec),
        0,
        DS41_DSPARK_STAGES,
        slots,
        DS41_DSPARK_LATENT,
        0,
        int(window),
        slots,
    )
    return head + struct.pack("<" + "q" * slots, *[int(x) for x in ring_pos])


def unpack_ds41_dspark_meta(payload: bytes) -> dict:
    if len(payload) < DS41_DSPARK_META_HEAD:
        raise EdpError("DSpark meta is too short")
    spec, flags, stages, slots, latent, pad, window, n_pos = struct.unpack_from("<HHHHHH i I", payload, 0)
    if flags != 0 or pad != 0:
        raise EdpError("DSpark meta flags are not zero")
    if stages != DS41_DSPARK_STAGES or slots != DS41_DSPARK_WINDOW_SLOTS or latent != DS41_DSPARK_LATENT:
        raise EdpError("DSpark meta geometry does not match")
    if n_pos != slots or len(payload) != DS41_DSPARK_META_HEAD + slots * 8:
        raise EdpError("DSpark meta size does not match its geometry")
    ring_pos = list(struct.unpack_from("<" + "q" * slots, payload, DS41_DSPARK_META_HEAD))
    return {"spec": spec, "stages": stages, "window_slots": slots, "latent": latent, "window": window, "ring_pos": ring_pos}


def unpack_mtp_prime(payload: bytes) -> dict:
    if len(payload) != MTP_PRIME_BYTES:
        raise EdpError("MTP prime record has the wrong size")
    k, flags, live, *rest = struct.unpack("<HH i 8i 8f", payload)
    if flags != 0:
        raise EdpError("MTP prime flags are not zero")
    if not 1 <= k <= 8:
        raise EdpError("MTP spec K is out of range")
    if live < 1:
        raise EdpError("MTP cache length is empty")
    return {"k": k, "live": live, "drafts": list(rest[:8]), "conf": list(rest[8:])}


def df2_meta_bytes(ring: int) -> int:
    return 12 + int(ring) * 8


def pack_df2_meta(layers: int, nkv: int, hd: int, ring: int, epoch: int, tags: list[int]) -> bytes:
    if len(tags) != ring:
        raise EdpError("DFlash2 tag count does not match the ring")
    return struct.pack("<HHHH i " + f"{ring}q", int(layers), int(nkv), int(hd), int(ring), int(epoch), *[int(t) for t in tags])


def unpack_df2_meta(payload: bytes) -> dict:
    if len(payload) < 12:
        raise EdpError("DFlash2 meta is too short")
    layers, nkv, hd, ring, epoch = struct.unpack_from("<HHHH i", payload, 0)
    if len(payload) != df2_meta_bytes(ring):
        raise EdpError("DFlash2 meta size does not match the ring")
    if layers < 1 or layers > 8 or nkv < 1 or hd < 1 or ring < 1:
        raise EdpError("DFlash2 geometry is empty")
    tags = list(struct.unpack_from("<" + f"{ring}q", payload, 12))
    return {"layers": layers, "nkv": nkv, "hd": hd, "ring": ring, "epoch": epoch, "tags": tags}


def pack(info: dict, sections: list[tuple]) -> bytes:
    """info keys match EdpInfo. sections are (kind, layer, aux, payload)."""
    body = bytearray(HEADER_BYTES)
    for kind, layer, aux, payload in sections:
        raw = bytes(payload)
        if len(raw) > 0xFFFFFFFF:
            raise EdpError("section is larger than 4 GiB")
        body += struct.pack("<HhHH I", kind, layer, aux, 0, len(raw))
        body += raw
    header = struct.pack(
        "<4sHH4s IIIII i ii I III I",
        MAGIC,
        VERSION,
        HEADER_BYTES,
        MODEL,
        int(info.get("flags", 0)),
        int(info["kv_format"]),
        int(info["n_layers"]),
        int(info["pos"]),
        int(info["max_ctx"]),
        int(info.get("first_token", -1)),
        int(info.get("ple0", 0)),
        int(info.get("ple1", 0)),
        len(sections),
        int(info.get("gdn_s_bytes", 0)),
        int(info.get("gdn_hist_bytes", 0)),
        int(info.get("ple_hist_bytes", 0)),
        0,
    )
    if len(header) != HEADER_BYTES:
        raise EdpError(f"header is {len(header)} bytes, not {HEADER_BYTES}")
    body[:HEADER_BYTES] = header
    return bytes(body) + struct.pack("<I", crc32(body))


def _snapshot(blob, copy_sections: bool) -> tuple[dict, list[tuple]]:
    """Check the CRC and the section bounds. Copy payloads only when the caller needs them."""
    if len(blob) < HEADER_BYTES + 4:
        raise EdpError("blob is too short")
    if blob[:4] != MAGIC:
        raise EdpError("bad magic")
    version, header_bytes = struct.unpack_from("<HH", blob, 4)
    if version != VERSION:
        raise EdpError("unsupported version")
    if header_bytes != HEADER_BYTES:
        raise EdpError("bad header size")
    model_tag = blob[8:12]
    if model_tag not in (MODEL, MODEL_DS41):
        raise EdpError("blob is not Qwen4-35B-A3B or DeepSeek-V4.1 (DS41)")
    fields = struct.unpack_from("<IIIII iii I III I", blob, 12)
    (flags, kv_format, n_layers, pos, max_ctx, first_token, ple0, ple1, n_sections,
     gdn_s, gdn_hist, ple_hist, reserved) = fields
    if reserved != 0:
        raise EdpError("reserved header field is not zero")
    end = len(blob) - 4
    got = struct.unpack_from("<I", blob, end)[0]
    # A slice of the snapshot would copy every byte. The CRC reads them in place.
    if got != crc32(memoryview(blob)[:end]):
        raise EdpError("CRC mismatch")
    at = HEADER_BYTES
    sections = []
    seen = 0
    while at < end:
        if end - at < 12:
            raise EdpError("truncated section header")
        kind, layer, aux, pad, nbytes = struct.unpack_from("<HhHHI", blob, at)
        if pad != 0:
            raise EdpError("section pad is not zero")
        if nbytes > end - (at + 12):
            raise EdpError("section overruns the blob")
        if copy_sections:
            payload = blob[at + 12:at + 12 + nbytes]
            if not isinstance(payload, bytes):
                payload = bytes(payload)
            sections.append((kind, layer, aux, payload))
        at += 12 + nbytes
        seen += 1
    if at != end:
        raise EdpError("blob length does not match its sections")
    if seen != n_sections:
        raise EdpError("section count does not match the header")
    info = {
        "flags": flags, "kv_format": kv_format, "n_layers": n_layers, "pos": pos, "max_ctx": max_ctx,
        "first_token": first_token, "ple0": ple0, "ple1": ple1, "n_sections": n_sections,
        "gdn_s_bytes": gdn_s, "gdn_hist_bytes": gdn_hist, "ple_hist_bytes": ple_hist,
        "model": model_tag.decode("ascii", "replace"),
    }
    return info, sections


def unpack(blob: bytes) -> tuple[dict, list[tuple]]:
    return _snapshot(blob, True)


def snapshot_info(blob) -> dict:
    """Header fields. The CRC and the section bounds are checked. Payloads are not copied.

    The router uses this after the prefill worker is already back in the pool. `unpack` is the
    same check and also returns each payload.
    """
    info, _sections = _snapshot(blob, False)
    return info


# Qwen4-35B-A3B geometry the engine uses when the manifest does not override it
# (include/strata/q4lite/q4_manifest.hpp defaults, full attention every 4th layer).
N_LAYERS = 40
N_KV = 2
HEAD_DIM = 256
N_HEAD = 16
GDN_K_HEADS = 16
GDN_V_HEADS = 32
GDN_DIM = 128
CONV_K = 4
IX_DIM = 128
IX_GROUP = 4
HC = 4
HIDDEN = 2048
PLE_CONV_K = 4
NGRAM = 3


def full_layers(n_layers: int = N_LAYERS, interval: int = 4) -> tuple[int, ...]:
    return tuple(i for i in range(n_layers) if (i + 1) % interval == 0)


def q4_bytes_per_head(head_dim: int = HEAD_DIM) -> int:
    """block_q4_0 is 18 bytes per 32 values (include/strata/kernels/kv_q4.hpp)."""
    if head_dim % 32 != 0:
        raise EdpError("head dim is not a multiple of 32")
    return (head_dim // 32) * 18


def _al16(n: int) -> int:
    return (n + 15) & ~15


def seal_block_bytes(kv_format: int) -> int:
    if kv_format == 5:
        return _SEAL4_BLOCK
    if kv_format == 6:
        return _SEAL2_BLOCK
    raise EdpError(f"kv format {kv_format} is not seal")


def seal_per_cell(kv_format: int, n_kv: int = N_KV, head_dim: int = HEAD_DIM) -> int:
    """Bytes of one token in one SealKV pool (K or V). sealkv_per_cell_bytes."""
    if head_dim % 128 != 0:
        raise EdpError("head dim is not a multiple of 128")
    return n_kv * (head_dim // 128) * (seal_block_bytes(kv_format) // _SEAL_BLOCK_TOKS)


def seal_aux_bytes(n_kv: int = N_KV, head_dim: int = HEAD_DIM) -> int:
    """Fixed sink + ring + sealed_until. sealkv_aux_bytes. Not part of the per-token figure."""
    sink = _al16(128 * n_kv * head_dim * 2)
    ring = _al16(256 * n_kv * head_dim * 2)
    return 2 * sink + 2 * ring + 16


def halo_ix_live(pos: int, group: int = IX_GROUP) -> tuple[int, int]:
    """Live fast-indexer bytes (blocks, envelopes). Both are 0 until a group is complete. attn_halo_ix_live."""
    g = group if group > 0 else 1
    blocks = pos // g if pos > 0 else 0
    n_sb = 0 if blocks == 0 else ((blocks - 1) // _IX_SB_BLOCKS) + 1
    return blocks * _IX_I8_BLOCK, n_sb * _IX_ENV_BLOCK


def kv_bytes_per_cell(kv_format: int, n_kv: int = N_KV, head_dim: int = HEAD_DIM) -> int:
    """Bytes of one token in one attention layer, every KV pool of that format added together."""
    scale = n_kv * (head_dim // 64) * 2
    q4 = n_kv * q4_bytes_per_head(head_dim)
    if kv_format == 0:
        return n_kv * head_dim * 2 * 2
    if kv_format in (1, 2):
        return n_kv * head_dim * 2 + scale * 2
    if kv_format == 4:
        return q4 * 2
    if kv_format == 3:
        return n_kv * head_dim + scale + q4
    if kv_format in (5, 6):
        return seal_per_cell(kv_format, n_kv, head_dim) * 2
    if kv_format == 7:
        return 2 * n_kv * (head_dim // 2 + head_dim // 16)
    raise EdpError(f"unknown kv format {kv_format}")


def gdn_bytes() -> tuple[int, int]:
    """Recurrent S and conv history of one GDN layer, in bytes."""
    conv_dim = 2 * GDN_K_HEADS * GDN_DIM + GDN_V_HEADS * GDN_DIM
    state = GDN_V_HEADS * GDN_DIM * GDN_DIM * 4
    hist = conv_dim * (CONV_K - 1) * 4
    return state, hist


def ple_hist_bytes() -> int:
    return HC * HIDDEN * (PLE_CONV_K - 1) * NGRAM * 4


def section_plan(pos: int, kv_format: int, n_full_layers: int | None = None, halo_ix: bool = False) -> list[tuple]:
    """(kind, layer, aux, nbytes) for a Qwen4-35B-A3B hand-off of `pos` resident tokens.

    Payloads are not built. The engine copies these sizes from the live device buffers
    (q4_mixers_fn.cu edp_spans); this list is the contract a GPU-free test can check.
    halo_ix is the Strix Halo fast indexer cache. It is off on the CUDA path.
    """
    if pos < 0:
        raise EdpError("pos is negative")
    layers = full_layers()
    if n_full_layers is not None and len(layers) != n_full_layers:
        raise EdpError("full-layer count does not match Qwen4-35B-A3B")
    per = _pool_per_cell(kv_format)
    gdn_s, gdn_h = gdn_bytes()
    tail = (IX_GROUP - 1) * IX_DIM * 4
    dead = IX_DIM * 4
    pooled = (pos // IX_GROUP + 1) * IX_DIM * 4
    aux = seal_aux_bytes() if kv_format in (5, 6) else 0
    i8_n, env_n = halo_ix_live(pos) if halo_ix else (0, 0)
    out = []
    for il in range(N_LAYERS):
        if il not in layers:
            out.append((KIND_GDN_S, il, 0, gdn_s))
            out.append((KIND_GDN_HIST, il, 0, gdn_h))
            continue
        for pool_i, each in enumerate(per):
            out.append((KIND_ATTN_KV, il, pool_i, each * pos))
        if aux:
            out.append((KIND_SEAL_AUX, il, 0, aux))
        if kv_format == 7:
            out.append((KIND_NVFP4_GS, il, 0, NVFP4_GS_BYTES))
        out.append((KIND_IX_TAIL, il, 0, tail))
        out.append((KIND_IX_DEAD, il, 0, dead))
        out.append((KIND_IX_POOLED, il, 0, pooled))
        out.append((KIND_IX_BLOCK, il, 0, 4))
        if halo_ix:
            out.append((KIND_IX_I8, il, 0, i8_n))
            out.append((KIND_IX_ENV, il, 0, env_n))
    out.append((KIND_PLE_HIST, -1, 0, ple_hist_bytes()))
    return out


def _pool_per_cell(kv_format: int) -> tuple[int, ...]:
    """Per-token size of each KV pool, in attn_kv_pool_specs order."""
    n_kv, hd = N_KV, HEAD_DIM
    scale = n_kv * (hd // 64) * 2
    q4 = n_kv * q4_bytes_per_head(hd)
    if kv_format == 0:
        cell = n_kv * hd * 2
        return (cell, cell)
    if kv_format in (1, 2):
        cell = n_kv * hd
        return (cell, cell, scale, scale)
    if kv_format == 4:
        return (q4, q4)
    if kv_format == 3:
        return (n_kv * hd, scale, q4)
    if kv_format in (5, 6):
        cell = seal_per_cell(kv_format, n_kv, hd)
        return (cell, cell)
    if kv_format == 7:
        codes = n_kv * (hd // 2)
        scales = n_kv * (hd // 16)
        return (codes, codes, scales, scales)
    raise EdpError(f"unknown kv format {kv_format}")


def attention_kv_bytes(pos: int, kv_format: int) -> int:
    """All 10 full-attention layers, KV pools only (the figure docs/QWEN4_35B.md quotes per token, times pos)."""
    return kv_bytes_per_cell(kv_format) * len(full_layers()) * pos
