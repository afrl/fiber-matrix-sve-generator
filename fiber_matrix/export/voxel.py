"""Periodic 2D/3D voxel grid rasterization and lossless export (`.vti`, `.npy`, HDF5).

Implements:
- Standard phase constants: ``PHASE_MATRIX``, ``PHASE_FIBER``, ``PHASE_PARTICLE``,
  ``PHASE_INTERPHASE``, ``PHASE_VOID``.
- :class:`VoxelGridResult`: structured cell-centered periodic voxel grid holding
  dominant ``phase_id``, volume-averaged composite ``phase_fractions`` (summing
  to ``1.0`` everywhere for FFT/spectral homogenization), and nematic-aligned
  local fiber ``tangent_vectors``.
- :func:`rasterize_rve_voxels`: two-stage fast sub-voxel volume-averaging
  rasterizer supporting ``FiberRVE`` (with coatings and 2D pores),
  ``ShapedFiberRVE2D`` (all 5 non-circular families including hollow tubular),
  ``DeformableCylinderRVE3D`` (curved fibers, coatings, voids),
  ``RigidNURBSPackingRVE3D`` (particles, normal-offset coatings, voids),
  ``VoidPackingRVE3D``, ``HybridRVE3D`` (fibers + particles + voids), and
  ``LaminateRVE3D`` (angle/cross plies + inter-ply + finite-thickness voids).
- Lossless exporters and round-trip loaders:
  - ``save_voxel_npy`` / ``load_voxel_npy`` (raw ``.npy`` + ``<stem>_metadata.npz``)
  - ``save_voxel_hdf5`` / ``load_voxel_hdf5`` (``h5py`` when available, with an
    in-house HDF5 Format Spec v2.0 binary writer/reader fallback)
  - ``save_voxel_vti`` / ``load_voxel_vti`` (pure-Python VTK XML ``ImageData``
    supporting both base64 ``"binary"`` and ``"ascii"`` encodings in VTK Fortran
    ordering, with zero ``vtk`` dependency).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import xml.etree.ElementTree as ET

import numpy as np

try:
    import h5py as _h5py
except ImportError:
    _h5py = None

from fiber_matrix.generation.nurbs_collision import (
    SurfaceCollisionMesh,
    generalized_winding_number,
)
from fiber_matrix.generation.shaped_packing_2d import (
    _boundary_polygon_vertices,
    _extract_periodic_shifts as _extract_2d_periodic_shifts,
)
from fiber_matrix.models.boundary import BoundaryType
from fiber_matrix.models.coating import CoatingSpec, offset_closed_nurbs_shape
from fiber_matrix.models.cross_section import _point_in_polygon_batch


# ---------------------------------------------------------------------------
# Phase ID Constants
# ---------------------------------------------------------------------------

PHASE_MATRIX: int = 0
PHASE_FIBER: int = 1
PHASE_PARTICLE: int = 2
PHASE_INTERPHASE: int = 3
PHASE_VOID: int = 4

_DEFAULT_PHASE_NAMES: Dict[int, str] = {
    PHASE_MATRIX: "matrix",
    PHASE_FIBER: "fiber",
    PHASE_PARTICLE: "particle",
    PHASE_INTERPHASE: "interphase",
    PHASE_VOID: "void",
}


# ---------------------------------------------------------------------------
# Pure-Python Official HDF5 Format Spec v2.0 Binary Writer & Reader
# (Used seamlessly when h5py is unavailable, e.g., Python 3.15 without wheels)
# ---------------------------------------------------------------------------

_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
_HDF5_UNDEF_ADDR = 0xFFFFFFFFFFFFFFFF
_MASK32 = 0xFFFFFFFF


def _rot32(x: int, k: int) -> int:
    return ((x << k) | (x >> (32 - k))) & _MASK32


def _hdf5_lookup3_checksum(data: Union[bytes, bytearray, memoryview]) -> int:
    """Exact Bob Jenkins lookup3 (hashlittle) 32-bit checksum used by HDF5 v2."""
    mv = memoryview(data)
    length = len(mv)
    a = b = c = (0xDEADBEEF + length) & _MASK32
    offset = 0
    rem = length

    while rem > 12:
        k0, k1, k2 = struct.unpack_from("<III", mv, offset)
        a = (a + k0) & _MASK32
        b = (b + k1) & _MASK32
        c = (c + k2) & _MASK32

        a = (a - c) & _MASK32
        a ^= _rot32(c, 4)
        c = (c + b) & _MASK32
        b = (b - a) & _MASK32
        b ^= _rot32(a, 6)
        a = (a + c) & _MASK32
        c = (c - b) & _MASK32
        c ^= _rot32(b, 8)
        b = (b + a) & _MASK32
        a = (a - c) & _MASK32
        a ^= _rot32(c, 16)
        c = (c + b) & _MASK32
        b = (b - a) & _MASK32
        b ^= _rot32(a, 19)
        a = (a + c) & _MASK32
        c = (c - b) & _MASK32
        c ^= _rot32(b, 4)
        b = (b + a) & _MASK32

        offset += 12
        rem -= 12

    if rem == 0:
        return c

    tail = bytes(mv[offset:]) + b"\x00" * (12 - rem)
    k0, k1, k2 = struct.unpack("<III", tail)
    a = (a + k0) & _MASK32
    b = (b + k1) & _MASK32
    c = (c + k2) & _MASK32

    c ^= b
    c = (c - _rot32(b, 14)) & _MASK32
    a ^= c
    a = (a - _rot32(c, 11)) & _MASK32
    b ^= a
    b = (b - _rot32(a, 25)) & _MASK32
    c ^= b
    c = (c - _rot32(b, 16)) & _MASK32
    a ^= c
    a = (a - _rot32(c, 4)) & _MASK32
    b ^= a
    b = (b - _rot32(a, 14)) & _MASK32
    c ^= b
    c = (c - _rot32(b, 24)) & _MASK32
    return c


def _hdf5_encode_dataspace(shape: Tuple[int, ...]) -> bytes:
    rank = len(shape)
    ds_type = 0 if rank == 0 else 1
    out = bytearray(struct.pack("<BBBB", 2, rank, 0, ds_type))
    for dim in shape:
        out.extend(struct.pack("<Q", int(dim)))
    return bytes(out)


def _hdf5_encode_datatype(arr: np.ndarray) -> Tuple[bytes, bytes]:
    """Encode NumPy array into (datatype_message_bytes, little_endian_raw_bytes)."""
    dt = arr.dtype
    if dt.kind == "b":
        c_arr = np.ascontiguousarray(arr.astype(np.uint8))
        msg = struct.pack("<BBBBIHH", 0x10, 0x00, 0x00, 0x00, 1, 0, 8)
        return msg, c_arr.tobytes()
    if dt.kind in ("i", "u"):
        itemsize = dt.itemsize
        if itemsize not in (1, 2, 4, 8):
            raise ValueError(f"Unsupported integer itemsize {itemsize} for HDF5.")
        le_dt = np.dtype(f"<{dt.kind}{itemsize}")
        c_arr = np.ascontiguousarray(arr.astype(le_dt))
        bf0 = 0x08 if dt.kind == "i" else 0x00
        msg = struct.pack("<BBBBIHH", 0x10, bf0, 0x00, 0x00, itemsize, 0, itemsize * 8)
        return msg, c_arr.tobytes()
    if dt.kind == "f":
        itemsize = dt.itemsize
        if itemsize == 8:
            c_arr = np.ascontiguousarray(arr.astype("<f8"))
            msg = struct.pack(
                "<BBBBIHHBBBBI",
                0x11, 0x20, 0x3F, 0x00, 8,
                0, 64, 52, 11, 0, 52, 1023,
            )
            return msg, c_arr.tobytes()
        if itemsize == 4:
            c_arr = np.ascontiguousarray(arr.astype("<f4"))
            msg = struct.pack(
                "<BBBBIHHBBBBI",
                0x11, 0x20, 0x1F, 0x00, 4,
                0, 32, 23, 8, 0, 23, 127,
            )
            return msg, c_arr.tobytes()
        raise ValueError(f"Unsupported float itemsize {itemsize} for HDF5.")
    if dt.kind in ("S", "U"):
        if dt.kind == "U":
            encoded = [str(x).encode("utf-8") for x in arr.ravel()]
            max_len = max((len(s) for s in encoded), default=1)
            max_len = max(max_len, 1)
            raw = b"".join(s.ljust(max_len, b"\x00") for s in encoded)
        else:
            max_len = max(dt.itemsize, 1)
            c_arr = np.ascontiguousarray(arr.astype(f"S{max_len}"))
            raw = c_arr.tobytes()
        # Class 3 (String), version 1, null-padded (1) + UTF-8 (1 << 4) = 0x11
        msg = struct.pack("<BBBBI", 0x13, 0x11, 0x00, 0x00, max_len)
        return msg, raw
    raise ValueError(f"Unsupported dtype {dt} for HDF5 serialization.")


def _hdf5_encode_attribute_msg(name: str, value: Any) -> bytes:
    name_b = name.encode("utf-8") + b"\x00"
    if isinstance(value, str):
        raw_str = value.encode("utf-8")
        str_len = max(len(raw_str), 1)
        if len(raw_str) == 0:
            raw_str = b"\x00"
        dtype_msg = struct.pack("<BBBBI", 0x13, 0x11, 0x00, 0x00, str_len)
        dspace_msg = _hdf5_encode_dataspace(())
        raw_val = raw_str
    elif isinstance(value, (bytes, bytearray)):
        raw_str = bytes(value)
        str_len = max(len(raw_str), 1)
        if len(raw_str) == 0:
            raw_str = b"\x00"
        dtype_msg = struct.pack("<BBBBI", 0x13, 0x11, 0x00, 0x00, str_len)
        dspace_msg = _hdf5_encode_dataspace(())
        raw_val = raw_str
    else:
        arr = np.asarray(value)
        dtype_msg, raw_val = _hdf5_encode_datatype(arr)
        dspace_msg = _hdf5_encode_dataspace(arr.shape)

    header = struct.pack(
        "<BBHHHB",
        3,
        0,
        len(name_b),
        len(dtype_msg),
        len(dspace_msg),
        1,  # UTF-8 name encoding
    )
    return header + name_b + dtype_msg + dspace_msg + raw_val


def _hdf5_encode_link_msg(name: str, target_addr: int) -> bytes:
    name_b = name.encode("utf-8")
    nlen = len(name_b)
    if nlen < 256:
        flags = 0x10  # 1-byte name length + charset present, hard link
        len_bytes = struct.pack("<B", nlen)
    elif nlen < 65536:
        flags = 0x11
        len_bytes = struct.pack("<H", nlen)
    else:
        raise ValueError(f"HDF5 link name too long: {nlen} bytes.")
    return struct.pack("<BBB", 1, flags, 1) + len_bytes + name_b + struct.pack("<Q", target_addr)


def _hdf5_wrap_ohdr(messages: Sequence[Tuple[int, bytes]]) -> bytes:
    body = bytearray()
    for msg_type, payload in messages:
        if len(payload) > 0xFFFF:
            raise ValueError(
                f"HDF5 header message type 0x{msg_type:02x} exceeds 65535 bytes ({len(payload)})."
            )
        body.extend(struct.pack("<BHB", msg_type, len(payload), 0))
        body.extend(payload)
    # OHDR v2, flags=0x02 (4-byte chunk0 size)
    prefix = b"OHDR" + struct.pack("<BBI", 2, 0x02, len(body)) + bytes(body)
    chk = _hdf5_lookup3_checksum(prefix)
    return prefix + struct.pack("<I", chk)


def _hdf5_build_dataset_block(
    arr: np.ndarray,
    attrs: Optional[Mapping[str, Any]],
    base_addr: int,
) -> bytes:
    """Build contiguous OHDR + raw data bytes for a dataset located at ``base_addr``."""
    arr_np = np.asarray(arr)
    dtype_msg, raw_bytes = _hdf5_encode_datatype(arr_np)
    dspace_msg = _hdf5_encode_dataspace(arr_np.shape)
    fill_msg = struct.pack("<BB", 3, 0x1A)  # v3: late alloc, write if set, fill undefined

    # Determine OHDR size with placeholder layout message (always 18 bytes)
    placeholder_layout = struct.pack("<BBQQ", 3, 1, 0, len(raw_bytes))
    msgs: List[Tuple[int, bytes]] = [
        (0x0001, dspace_msg),
        (0x0003, dtype_msg),
        (0x0005, fill_msg),
        (0x0008, placeholder_layout),
    ]
    if attrs:
        for k, v in attrs.items():
            msgs.append((0x000C, _hdf5_encode_attribute_msg(k, v)))

    ohdr_len = len(_hdf5_wrap_ohdr(msgs))
    data_addr = _HDF5_UNDEF_ADDR if len(raw_bytes) == 0 else (base_addr + ohdr_len)
    msgs[3] = (0x0008, struct.pack("<BBQQ", 3, 1, data_addr, len(raw_bytes)))
    ohdr = _hdf5_wrap_ohdr(msgs)
    return ohdr + raw_bytes


def _write_hdf5_pure_python(
    path: Path,
    datasets: Mapping[str, np.ndarray],
    root_attrs: Optional[Mapping[str, Any]] = None,
    subgroups: Optional[Mapping[str, Mapping[str, np.ndarray]]] = None,
) -> None:
    """Write a spec-compliant HDF5 v2.0 binary file with root datasets, subgroups, and attrs."""
    buf = bytearray(48)  # Reserve 48 bytes for Superblock v2

    link_info_msg = struct.pack("<BBQQ", 0, 0, _HDF5_UNDEF_ADDR, _HDF5_UNDEF_ADDR)
    root_links: List[Tuple[str, int]] = []

    # 1. Write root-level datasets
    for name, arr in datasets.items():
        dset_addr = len(buf)
        block = _hdf5_build_dataset_block(arr, None, dset_addr)
        buf.extend(block)
        root_links.append((name, dset_addr))

    # 2. Write subgroups and their datasets
    if subgroups:
        for gname, gdatasets in subgroups.items():
            sub_links: List[Tuple[str, int]] = []
            for dname, arr in gdatasets.items():
                dset_addr = len(buf)
                block = _hdf5_build_dataset_block(arr, None, dset_addr)
                buf.extend(block)
                sub_links.append((dname, dset_addr))
            grp_addr = len(buf)
            grp_msgs: List[Tuple[int, bytes]] = [(0x0002, link_info_msg)]
            for dname, daddr in sub_links:
                grp_msgs.append((0x0006, _hdf5_encode_link_msg(dname, daddr)))
            buf.extend(_hdf5_wrap_ohdr(grp_msgs))
            root_links.append((gname, grp_addr))

    # 3. Write root group OHDR
    root_addr = len(buf)
    root_msgs: List[Tuple[int, bytes]] = [(0x0002, link_info_msg)]
    for name, target_addr in root_links:
        root_msgs.append((0x0006, _hdf5_encode_link_msg(name, target_addr)))
    if root_attrs:
        for k, v in root_attrs.items():
            root_msgs.append((0x000C, _hdf5_encode_attribute_msg(k, v)))
    buf.extend(_hdf5_wrap_ohdr(root_msgs))

    # 4. Finalize Superblock v2 at offset 0
    eof_addr = len(buf)
    sb_prefix = (
        _HDF5_SIGNATURE
        + struct.pack(
            "<BBBBQQQQ",
            2,  # superblock version
            8,  # size of offsets
            8,  # size of lengths
            0,  # consistency flags
            0,  # base address
            _HDF5_UNDEF_ADDR,  # superblock extension address
            eof_addr,
            root_addr,
        )
    )
    sb_chk = _hdf5_lookup3_checksum(sb_prefix)
    buf[0:48] = sb_prefix + struct.pack("<I", sb_chk)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _hdf5_decode_dataspace(data: bytes) -> Tuple[int, ...]:
    ver = data[0]
    rank = data[1]
    if ver == 2:
        offset = 4
    elif ver == 1:
        offset = 8
    else:
        raise ValueError(f"Unsupported HDF5 dataspace version {ver}.")
    dims = tuple(struct.unpack_from("<Q", data, offset + 8 * i)[0] for i in range(rank))
    return dims


def _hdf5_decode_datatype(data: bytes) -> Tuple[str, np.dtype, int]:
    """Return (kind_tag, numpy_dtype, elem_size) from an HDF5 datatype message."""
    cv = data[0]
    cls = cv & 0x0F
    bf0 = data[1]
    size = struct.unpack_from("<I", data, 4)[0]
    if cls == 0:  # Fixed-point integer
        is_signed = bool(bf0 & 0x08)
        endian = ">" if (bf0 & 0x01) else "<"
        kind = "i" if is_signed else "u"
        return "numeric", np.dtype(f"{endian}{kind}{size}"), size
    if cls == 1:  # Floating-point
        endian = ">" if (bf0 & 0x01) else "<"
        return "numeric", np.dtype(f"{endian}f{size}"), size
    if cls == 3:  # Fixed-length string
        return "string", np.dtype(f"S{size}"), size
    raise ValueError(f"Unsupported HDF5 datatype class {cls}.")


def _hdf5_decode_value(kind: str, dt: np.dtype, shape: Tuple[int, ...], raw: bytes) -> Any:
    if kind == "string":
        if len(shape) == 0:
            return raw.rstrip(b"\x00").decode("utf-8")
        arr = np.frombuffer(raw, dtype=dt).reshape(shape)
        flat = [bytes(x).rstrip(b"\x00").decode("utf-8") for x in arr.ravel()]
        return np.array(flat, dtype=object).reshape(shape)
    arr = np.frombuffer(raw, dtype=dt).copy()
    if len(shape) == 0:
        return arr[0].item()
    return arr.reshape(shape)


def _hdf5_parse_ohdr(buf: bytes, addr: int) -> List[Tuple[int, bytes]]:
    if buf[addr : addr + 4] != b"OHDR":
        raise ValueError(f"Expected OHDR v2 signature at offset {addr}.")
    ver = buf[addr + 4]
    if ver != 2:
        raise ValueError(f"Unsupported OHDR version {ver}.")
    flags = buf[addr + 5]
    pos = addr + 6
    if flags & 0x20:  # timestamps present (4 x uint32)
        pos += 16
    if flags & 0x10:  # non-default phase change values (2 x uint16)
        pos += 4
    csize_code = flags & 0x03
    if csize_code == 0:
        chunk_size = buf[pos]
        pos += 1
    elif csize_code == 1:
        chunk_size = struct.unpack_from("<H", buf, pos)[0]
        pos += 2
    elif csize_code == 2:
        chunk_size = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
    else:
        chunk_size = struct.unpack_from("<Q", buf, pos)[0]
        pos += 8

    chunk_end = pos + chunk_size
    expected_chk = struct.unpack_from("<I", buf, chunk_end)[0]
    actual_chk = _hdf5_lookup3_checksum(memoryview(buf)[addr:chunk_end])
    if actual_chk != expected_chk:
        raise ValueError(
            f"HDF5 OHDR checksum mismatch at offset {addr}: expected 0x{expected_chk:08x}, got 0x{actual_chk:08x}."
        )

    creation_order_tracked = bool(flags & 0x04)
    msgs: List[Tuple[int, bytes]] = []
    while pos < chunk_end:
        if chunk_end - pos < 4:
            break
        mtype, msize, _mflags = struct.unpack_from("<BHB", buf, pos)
        pos += 4
        if creation_order_tracked:
            pos += 2
        payload = buf[pos : pos + msize]
        pos += msize
        msgs.append((mtype, payload))
    return msgs


def _hdf5_parse_link(payload: bytes) -> Tuple[str, int]:
    ver = payload[0]
    if ver != 1:
        raise ValueError(f"Unsupported HDF5 link message version {ver}.")
    flags = payload[1]
    pos = 2
    link_type = 0
    if flags & 0x08:
        link_type = payload[pos]
        pos += 1
    if link_type != 0:
        raise ValueError(f"Unsupported non-hard HDF5 link type {link_type}.")
    if flags & 0x04:
        pos += 8  # creation order
    if flags & 0x10:
        pos += 1  # charset
    nlen_code = flags & 0x03
    if nlen_code == 0:
        nlen = payload[pos]
        pos += 1
    elif nlen_code == 1:
        nlen = struct.unpack_from("<H", payload, pos)[0]
        pos += 2
    elif nlen_code == 2:
        nlen = struct.unpack_from("<I", payload, pos)[0]
        pos += 4
    else:
        nlen = struct.unpack_from("<Q", payload, pos)[0]
        pos += 8
    name = payload[pos : pos + nlen].decode("utf-8")
    pos += nlen
    target_addr = struct.unpack_from("<Q", payload, pos)[0]
    return name, target_addr


def _hdf5_parse_attr(payload: bytes) -> Tuple[str, Any]:
    ver = payload[0]
    if ver != 3:
        raise ValueError(f"Unsupported HDF5 attribute message version {ver}.")
    name_size, dt_size, ds_size = struct.unpack_from("<HHH", payload, 2)
    pos = 9  # ver(1) + flags(1) + sizes(6) + name_encoding(1)
    name = payload[pos : pos + name_size].rstrip(b"\x00").decode("utf-8")
    pos += name_size
    dt_bytes = payload[pos : pos + dt_size]
    pos += dt_size
    ds_bytes = payload[pos : pos + ds_size]
    pos += ds_size
    raw = payload[pos:]
    kind, dt, _ = _hdf5_decode_datatype(dt_bytes)
    shape = _hdf5_decode_dataspace(ds_bytes)
    val = _hdf5_decode_value(kind, dt, shape, raw)
    return name, val


def _hdf5_parse_object(buf: bytes, addr: int) -> Dict[str, Any]:
    msgs = _hdf5_parse_ohdr(buf, addr)
    links: Dict[str, int] = {}
    attrs: Dict[str, Any] = {}
    dspace_bytes: Optional[bytes] = None
    dtype_bytes: Optional[bytes] = None
    layout_bytes: Optional[bytes] = None

    for mtype, payload in msgs:
        if mtype == 0x0006:
            lname, taddr = _hdf5_parse_link(payload)
            links[lname] = taddr
        elif mtype == 0x000C:
            aname, aval = _hdf5_parse_attr(payload)
            attrs[aname] = aval
        elif mtype == 0x0001:
            dspace_bytes = payload
        elif mtype == 0x0003:
            dtype_bytes = payload
        elif mtype == 0x0008:
            layout_bytes = payload

    if layout_bytes is not None and dspace_bytes is not None and dtype_bytes is not None:
        lver = layout_bytes[0]
        lcls = layout_bytes[1]
        if lver != 3 or lcls != 1:
            raise ValueError(f"Unsupported HDF5 data layout (ver={lver}, class={lcls}).")
        data_addr, data_size = struct.unpack_from("<QQ", layout_bytes, 2)
        raw = b"" if (data_size == 0 or data_addr == _HDF5_UNDEF_ADDR) else buf[data_addr : data_addr + data_size]
        kind, dt, _ = _hdf5_decode_datatype(dtype_bytes)
        shape = _hdf5_decode_dataspace(dspace_bytes)
        data = _hdf5_decode_value(kind, dt, shape, raw)
        return {"kind": "dataset", "data": data, "attrs": attrs}

    children = {lname: _hdf5_parse_object(buf, taddr) for lname, taddr in links.items()}
    return {"kind": "group", "children": children, "attrs": attrs}


def _read_hdf5_pure_python(path: Path) -> Dict[str, Any]:
    buf = path.read_bytes()
    if len(buf) < 48 or buf[:8] != _HDF5_SIGNATURE:
        raise ValueError(f"File '{path}' is not a valid HDF5 file (bad signature).")
    ver = buf[8]
    if ver != 2:
        raise ValueError(
            f"Pure-Python HDF5 reader supports Superblock v2 (got version {ver}); install h5py for legacy v0/v1 files."
        )
    off_size, len_size = buf[9], buf[10]
    if off_size != 8 or len_size != 8:
        raise ValueError(f"Unsupported HDF5 offset/length sizes ({off_size}, {len_size}).")
    expected_chk = struct.unpack_from("<I", buf, 44)[0]
    actual_chk = _hdf5_lookup3_checksum(memoryview(buf)[0:44])
    if actual_chk != expected_chk:
        raise ValueError(
            f"HDF5 superblock checksum mismatch: expected 0x{expected_chk:08x}, got 0x{actual_chk:08x}."
        )
    root_addr = struct.unpack_from("<Q", buf, 36)[0]
    return _hdf5_parse_object(buf, root_addr)


def _write_hdf5_structured(
    path: Union[str, Path],
    datasets: Mapping[str, np.ndarray],
    root_attrs: Optional[Mapping[str, Any]] = None,
    subgroups: Optional[Mapping[str, Mapping[str, np.ndarray]]] = None,
) -> Path:
    """Write structured HDF5 datasets/subgroups/attrs using h5py if available, else HDF5 v2."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _h5py is not None:
        with _h5py.File(out_path, "w") as f:
            for name, arr in datasets.items():
                arr_np = np.asarray(arr)
                if arr_np.dtype.kind == "U":
                    encoded = [str(x).encode("utf-8") for x in arr_np.ravel()]
                    max_len = max((len(s) for s in encoded), default=1)
                    arr_np = np.array(encoded, dtype=f"S{max(max_len, 1)}").reshape(arr_np.shape)
                f.create_dataset(name, data=arr_np)
            if subgroups:
                for gname, gdatasets in subgroups.items():
                    grp = f.create_group(gname)
                    for dname, arr in gdatasets.items():
                        grp.create_dataset(dname, data=np.asarray(arr))
            if root_attrs:
                for k, v in root_attrs.items():
                    f.attrs[k] = v
        return out_path

    _write_hdf5_pure_python(out_path, datasets=datasets, root_attrs=root_attrs, subgroups=subgroups)
    return out_path


def _read_hdf5_structured(path: Union[str, Path]) -> Dict[str, Any]:
    """Read structured HDF5 datasets/subgroups/attrs using h5py if available, else HDF5 v2."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"HDF5 file does not exist: {in_path}")
    if _h5py is not None:
        def _read_node(obj: Any) -> Dict[str, Any]:
            attrs = {}
            for k, v in obj.attrs.items():
                if isinstance(v, bytes):
                    attrs[k] = v.decode("utf-8")
                elif isinstance(v, np.bytes_):
                    attrs[k] = bytes(v).decode("utf-8")
                else:
                    attrs[k] = v
            if isinstance(obj, _h5py.Dataset):
                data = obj[()]
                if isinstance(data, np.ndarray) and data.dtype.kind == "S":
                    flat = [bytes(x).rstrip(b"\x00").decode("utf-8") for x in data.ravel()]
                    data = np.array(flat, dtype=object).reshape(data.shape)
                return {"kind": "dataset", "data": data, "attrs": attrs}
            children = {k: _read_node(obj[k]) for k in obj.keys()}
            return {"kind": "group", "children": children, "attrs": attrs}

        with _h5py.File(in_path, "r") as f:
            return _read_node(f)

    return _read_hdf5_pure_python(in_path)


# ---------------------------------------------------------------------------
# VoxelGridResult Dataclass
# ---------------------------------------------------------------------------


@dataclass
class VoxelGridResult:
    """Periodic cell-centered 3D voxel grid for FFT / spectral homogenization.

    Attributes
    ----------
    shape : Tuple[int, int, int]
        Grid resolution ``(Nx, Ny, Nz)``.
    origin : np.ndarray
        Domain origin ``(x0, y0, z0)`` of shape ``(3,)``.
    spacing : np.ndarray
        Voxel dimensions ``(dx, dy, dz) = (Lx/Nx, Ly/Ny, Lz/Nz)`` of shape ``(3,)``.
    periodic_axes : Tuple[bool, bool, bool]
        Per-axis periodicity flags ``(px, py, pz)``.
    phase_id : np.ndarray
        Dominant phase ID per voxel, shape ``(Nx, Ny, Nz)``, ``int32``.
    phase_fractions : Dict[str, np.ndarray]
        Per-phase volume fraction arrays, each shape ``(Nx, Ny, Nz)``, ``float64``
        in ``[0, 1]``, summing to ``1.0`` at every voxel.
    tangent_vectors : np.ndarray
        Unit local fiber tangent vectors of shape ``(Nx, Ny, Nz, 3)``, ``float64``
        (zero on non-fiber voxels).
    phase_map : Dict[int, str]
        Mapping from integer phase ID to canonical phase name.
    """

    shape: Tuple[int, int, int]
    origin: np.ndarray
    spacing: np.ndarray
    periodic_axes: Tuple[bool, bool, bool]
    phase_id: np.ndarray
    phase_fractions: Dict[str, np.ndarray]
    tangent_vectors: np.ndarray
    phase_map: Dict[int, str]

    @property
    def global_phase_fractions(self) -> Dict[str, float]:
        """Mean volume fraction of each phase across the entire voxel grid."""
        return {name: float(np.mean(arr)) for name, arr in self.phase_fractions.items()}


# ---------------------------------------------------------------------------
# Vectorized Geometry Evaluators for Voxel Rasterization
# ---------------------------------------------------------------------------


def _polygon_signed_distance_batch(points_2d: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Exact vectorized signed distance from ``(M, 2)`` points to CCW closed ``poly (K, 2)``.

    Negative strictly inside, positive strictly outside.
    """
    pts = np.asarray(points_2d, dtype=np.float64)
    m = pts.shape[0]
    if m == 0:
        return np.empty((0,), dtype=np.float64)

    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a  # (K, 2)
    ab2 = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    safe_ab2 = np.where(ab2 > 1e-300, ab2, 1.0)

    min_d2 = np.full(m, np.inf, dtype=np.float64)
    chunk = 4096
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        q = pts[s:e]  # (C, 2)
        ap = q[:, np.newaxis, :] - a[np.newaxis, :, :]  # (C, K, 2)
        t = (ap[:, :, 0] * ab[np.newaxis, :, 0] + ap[:, :, 1] * ab[np.newaxis, :, 1]) / safe_ab2[np.newaxis, :]
        t = np.where(ab2[np.newaxis, :] > 1e-300, np.clip(t, 0.0, 1.0), 0.0)
        dx = ap[:, :, 0] - t * ab[np.newaxis, :, 0]
        dy = ap[:, :, 1] - t * ab[np.newaxis, :, 1]
        min_d2[s:e] = np.min(dx * dx + dy * dy, axis=1)

    dist = np.sqrt(np.maximum(min_d2, 0.0))
    inside = _point_in_polygon_batch(pts, poly)
    return np.where(inside, -dist, dist)


def _polyline_flat_capped_sd_and_tangent(
    pts: np.ndarray,
    poly: np.ndarray,
    tans: np.ndarray,
    radius: float,
    *,
    is_continuous: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact signed distance & local tangent for a 3D circular tube along ``poly (M, 3)``.

    For ``is_continuous=False``, enforces exact flat end caps at ``poly[0]`` and
    ``poly[-1]`` using end tangents ``tans[0]`` and ``tans[-1]`` so chopped fiber
    volumes and open-ended coaxial coating sleeves match analytical values exactly.
    """
    n_pts = pts.shape[0]
    if n_pts == 0:
        return np.empty((0,), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    p0 = poly[:-1]  # (S, 3)
    d = poly[1:] - p0  # (S, 3)
    d2 = np.sum(d * d, axis=1)
    safe_d2 = np.where(d2 > 1e-300, d2, 1.0)
    n_seg = p0.shape[0]

    sd_out = np.empty(n_pts, dtype=np.float64)
    tan_out = np.empty((n_pts, 3), dtype=np.float64)

    t0 = tans[0]
    t1 = tans[-1]
    r0 = poly[0]
    r1 = poly[-1]
    seg_lens = np.sqrt(np.maximum(d2, 0.0))
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum_s[-1])
    same_hemi = float(np.dot(t0, t1)) > 0.5

    chunk = 4096
    for s in range(0, n_pts, chunk):
        e = min(s + chunk, n_pts)
        q = pts[s:e]  # (C, 3)
        c_len = q.shape[0]
        ap = q[:, np.newaxis, :] - p0[np.newaxis, :, :]  # (C, S, 3)
        u = np.sum(ap * d[np.newaxis, :, :], axis=2) / safe_d2[np.newaxis, :]
        u_clamped = np.where(d2[np.newaxis, :] > 1e-300, np.clip(u, 0.0, 1.0), 0.0)
        diff = ap - u_clamped[:, :, np.newaxis] * d[np.newaxis, :, :]
        dist2 = np.sum(diff * diff, axis=2)

        best_e = np.argmin(dist2, axis=1)
        idx = np.arange(c_len)
        best_u = u_clamped[idx, best_e]
        best_dist = np.sqrt(np.maximum(dist2[idx, best_e], 0.0))

        # Interpolate and unit-normalize tangent along best segment
        t_interp = (1.0 - best_u)[:, np.newaxis] * tans[best_e] + best_u[:, np.newaxis] * tans[best_e + 1]
        tn = np.linalg.norm(t_interp, axis=1, keepdims=True)
        t_interp = np.where(tn > 1e-15, t_interp / np.maximum(tn, 1e-15), tans[best_e])
        tan_out[s:e] = t_interp

        if is_continuous:
            sd_out[s:e] = best_dist - radius
        else:
            sd_seg = best_dist - radius
            # Flat cap at s = 0
            at_start = (best_e == 0) & (best_u <= 1e-12)
            # Flat cap at s = L
            at_end = (best_e == n_seg - 1) & (best_u >= 1.0 - 1e-12)
            interior = ~(at_start | at_end)

            if np.any(interior):
                qi = q[interior]
                sd_rad_i = sd_seg[interior]
                ax0 = -((qi - r0[np.newaxis, :]) @ t0)  # < 0 inside start cap, > 0 past start cap
                ax1 = (qi - r1[np.newaxis, :]) @ t1    # < 0 inside end cap, > 0 past end cap
                if same_hemi:
                    ax_cap = np.maximum(ax0, ax1)
                else:
                    s_proj = cum_s[best_e[interior]] + best_u[interior] * seg_lens[best_e[interior]]
                    ax_cap = np.where(s_proj <= 0.5 * total_len, ax0, ax1)
                sd_seg[interior] = np.where(
                    (ax_cap <= 0.0) & (sd_rad_i <= 0.0),
                    np.maximum(ax_cap, sd_rad_i),
                    np.hypot(np.maximum(ax_cap, 0.0), np.maximum(sd_rad_i, 0.0)),
                )

            if np.any(at_start):
                qs = q[at_start]
                rel = qs - r0[np.newaxis, :]
                ax = -(rel @ t0)  # > 0 past start cap
                rad_vec = rel + ax[:, np.newaxis] * t0[np.newaxis, :]
                d_rad = np.linalg.norm(rad_vec, axis=1) - radius
                sd_cap = np.where(
                    (ax <= 0.0) & (d_rad <= 0.0),
                    np.maximum(ax, d_rad),
                    np.hypot(np.maximum(ax, 0.0), np.maximum(d_rad, 0.0)),
                )
                sd_seg[at_start] = sd_cap

            if np.any(at_end):
                qe = q[at_end]
                rel = qe - r1[np.newaxis, :]
                ax = rel @ t1  # > 0 past end cap
                rad_vec = rel - ax[:, np.newaxis] * t1[np.newaxis, :]
                d_rad = np.linalg.norm(rad_vec, axis=1) - radius
                sd_cap = np.where(
                    (ax <= 0.0) & (d_rad <= 0.0),
                    np.maximum(ax, d_rad),
                    np.hypot(np.maximum(ax, 0.0), np.maximum(d_rad, 0.0)),
                )
                sd_seg[at_end] = sd_cap
            sd_out[s:e] = sd_seg

    return sd_out, tan_out


def _nurbs_inside_mask_fast(
    mesh: SurfaceCollisionMesh, local_points: np.ndarray
) -> np.ndarray:
    """Fast exact inside/outside predicate (``W > 0.5``) skipping BVH closest-point distance."""
    pts = np.atleast_2d(np.asarray(local_points, dtype=np.float64))
    m = pts.shape[0]
    inside = np.zeros(m, dtype=bool)
    if m == 0:
        return inside
    in_aabb = (
        (pts[:, 0] >= mesh.local_aabb_min[0]) & (pts[:, 0] <= mesh.local_aabb_max[0])
        & (pts[:, 1] >= mesh.local_aabb_min[1]) & (pts[:, 1] <= mesh.local_aabb_max[1])
        & (pts[:, 2] >= mesh.local_aabb_min[2]) & (pts[:, 2] <= mesh.local_aabb_max[2])
    )
    if not np.any(in_aabb):
        return inside
    in_idx = np.flatnonzero(in_aabb)
    d_c = pts[in_idx] - mesh.centroid[np.newaxis, :]
    r2 = d_c[:, 0] * d_c[:, 0] + d_c[:, 1] * d_c[:, 1] + d_c[:, 2] * d_c[:, 2]
    def_in = r2 < mesh._inscribed_radius_sq
    if np.any(def_in):
        inside[in_idx[def_in]] = True
    need_w = (~def_in) & (r2 <= mesh._circumscribed_radius_sq * (1.0 + 1e-12) + 1e-300)
    if np.any(need_w):
        w_idx = in_idx[need_w]
        w = generalized_winding_number(pts[w_idx], mesh.vertices, mesh.triangles)
        inside[w_idx] = w > 0.5
    return inside


class _SceneEvaluator:
    """Unified multi-phase signed-distance & tangent evaluator for any RVE source."""

    def __init__(self, source: Any, thickness: float) -> None:
        self.source = source
        self.is_2d: bool = False
        self.origin: np.ndarray = np.zeros(3, dtype=np.float64)
        self.dims: np.ndarray = np.ones(3, dtype=np.float64)
        self.periodic_axes: Tuple[bool, bool, bool] = (True, True, True)

        # Active phase layers: list of (phase_id, phase_name)
        self.coating_layers: List[Tuple[int, str]] = []
        self.has_fiber: bool = False
        self.has_particle: bool = False
        self.has_void: bool = False

        # Primitive lists
        # 2D circles: list of (cx, cy, r)
        self._circles_core: List[Tuple[float, float, float]] = []
        self._circles_coat: List[List[Tuple[float, float, float]]] = []
        # 2D shaped fibers: list of (outer_poly, inner_poly_or_None, aabb_min, aabb_max)
        self._shaped_2d: List[Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]] = []
        # 2D pores: list of (poly, aabb_min, aabb_max)
        self._pores_2d: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        # 3D cylinders: list of (poly, tans, r_core, cum_ts, is_cont, aabb_min, aabb_max)
        self._cylinders_3d: List[
            Tuple[np.ndarray, np.ndarray, float, Tuple[float, ...], bool, np.ndarray, np.ndarray]
        ] = []
        # 3D straight laminate fibers: list of (p0, d_unit, radius, aabb_min, aabb_max)
        self._lam_fibers_3d: List[Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]] = []
        # 3D finite-thickness laminate voids (analytic ellipsoid/rect): list of dicts
        self._lam_voids_analytic: List[Dict[str, Any]] = []
        # 3D NURBS bodies (particles, particle coatings, voids):
        # each entry: (mesh, pos_world, R_p, aabb_min, aabb_max)
        self._particles_nurbs: List[Tuple[SurfaceCollisionMesh, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._particle_coats_nurbs: List[
            List[Tuple[SurfaceCollisionMesh, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = []
        self._voids_nurbs: List[Tuple[SurfaceCollisionMesh, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        self._build_from_source(source, thickness)

    def _register_coating_spec(self, coating: Optional[CoatingSpec]) -> Tuple[float, ...]:
        if coating is None:
            return ()
        if not isinstance(coating, CoatingSpec):
            raise ValueError(f"Expected CoatingSpec or None, got {type(coating).__name__}.")
        raw_names = coating.layer_group_names()
        if coating.combine_layers_in_group or coating.num_layers == 1:
            nm = raw_names[0].lower() if raw_names[0] == "Interphase" else raw_names[0]
            if not self.coating_layers:
                self.coating_layers = [(PHASE_INTERPHASE, nm)]
            return coating.cumulative_thicknesses
        # Multi-layer distinct groups
        layers: List[Tuple[int, str]] = []
        next_id = 5
        for idx, gname in enumerate(raw_names):
            pid = PHASE_INTERPHASE if idx == 0 else next_id
            if idx > 0:
                next_id += 1
            nm = gname.lower() if gname.startswith("Interphase") else gname
            layers.append((pid, nm))
        self.coating_layers = layers
        return coating.cumulative_thicknesses

    def _build_from_source(self, source: Any, thickness: float) -> None:
        # 1. Detect 3D domain-backed RVEs
        domain = getattr(source, "domain", None)
        if domain is not None and hasattr(domain, "origin") and hasattr(domain, "dims"):
            self.is_2d = False
            self.origin = np.asarray(domain.origin, dtype=np.float64).copy()
            self.dims = np.asarray(domain.dims, dtype=np.float64).copy()
            self.periodic_axes = tuple(bool(x) for x in domain.periodic_axes)
            self._build_3d_source(source, domain)
            return

        # 2. Detect 2D RVEs (FiberRVE or ShapedFiberRVE2D)
        boundaries = getattr(source, "boundaries", None)
        if boundaries:
            self.is_2d = True
            verts = _boundary_polygon_vertices(boundaries)
            lo = verts.min(axis=0)
            hi = verts.max(axis=0)
            self.origin = np.array([float(lo[0]), float(lo[1]), 0.0], dtype=np.float64)
            self.dims = np.array([float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(thickness)], dtype=np.float64)
            # Determine exact Cartesian X/Y periodicity of the axis-aligned bounding box.
            # Note: non-rectangular periodic cells (e.g., hexagonal AABB of width 2s)
            # are only Cartesian-periodic along axes whose exact lattice vector equals
            # the AABB span (never falsely marking non-Cartesian oblique axes periodic).
            shifts_2d = _extract_2d_periodic_shifts(boundaries, max_ring=1)
            px = any(
                abs(abs(float(s[0])) - self.dims[0]) <= 1e-6 * max(self.dims[0], 1.0)
                and abs(float(s[1])) <= 1e-6 * max(self.dims[1], 1.0)
                for s in shifts_2d
            )
            py = any(
                abs(abs(float(s[1])) - self.dims[1]) <= 1e-6 * max(self.dims[1], 1.0)
                and abs(float(s[0])) <= 1e-6 * max(self.dims[0], 1.0)
                for s in shifts_2d
            )
            self.periodic_axes = (px, py, True)
            self._build_2d_source(source, boundaries, shifts_2d, lo, hi)
            return

        raise ValueError(
            f"Unsupported RVE source type {type(source).__name__!r} for voxel rasterization."
        )

    def _build_2d_source(
        self,
        source: Any,
        boundaries: Sequence[Any],
        shifts_2d: Sequence[np.ndarray],
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> None:
        fibers = getattr(source, "fibers", []) or []
        coating: Optional[CoatingSpec] = getattr(source, "coating", None)
        pores_2d = getattr(source, "pores_2d", []) or []

        # Distinguish circular FiberRVE vs ShapedFiberRVE2D
        if fibers and hasattr(fibers[0], "section"):
            # ShapedFiberRVE2D
            self.has_fiber = True
            for f in fibers:
                is_hollow = bool(f.section.is_hollow)
                if is_hollow:
                    self.has_void = True
                n_out = len(f.section.outer_vertices) if (
                    f.section.is_polygonal and f.section.outer_vertices is not None
                ) else 96
                for sh in shifts_2d:
                    if f.section.is_polygonal and f.section.outer_vertices is not None:
                        c = math.cos(f.angle)
                        s = math.sin(f.angle)
                        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
                        poly_out = f.section.outer_vertices @ rot.T + (f.center + sh)[np.newaxis, :]
                    else:
                        poly_out = f.world_outer_polygon(n_pts=n_out, shift=sh)
                    bmin = poly_out.min(axis=0)
                    bmax = poly_out.max(axis=0)
                    if bmax[0] < lo[0] or bmin[0] > hi[0] or bmax[1] < lo[1] or bmin[1] > hi[1]:
                        continue
                    poly_in = f.world_inner_polygon(n_pts=64, shift=sh) if is_hollow else None
                    self._shaped_2d.append((poly_out, poly_in, bmin, bmax))
        elif fibers:
            # Circular FiberRVE
            self.has_fiber = True
            cum_t = self._register_coating_spec(coating)
            cum_off = coating.cumulative_offsets if coating is not None else ()
            max_ext = coating.max_outer_extent_increase if coating is not None else 0.0
            n_coat_groups = len(self.coating_layers)
            self._circles_coat = [[] for _ in range(n_coat_groups)]

            for f in fibers:
                c0 = np.asarray(f.center, dtype=np.float64)[:2]
                r0 = float(f.radius)
                r_env = r0 + max_ext
                for sh in shifts_2d:
                    cx = float(c0[0] + sh[0])
                    cy = float(c0[1] + sh[1])
                    if (
                        cx + r_env < lo[0]
                        or cx - r_env > hi[0]
                        or cy + r_env < lo[1]
                        or cy - r_env > hi[1]
                    ):
                        continue
                    self._circles_core.append((cx, cy, r0))
                    if coating is not None:
                        if coating.combine_layers_in_group:
                            # Outermost boundary defines combined interphase envelope
                            ox, oy = cum_off[-1]
                            self._circles_coat[0].append((cx + ox, cy + oy, r0 + cum_t[-1]))
                        else:
                            for k_idx, (tk, (ox, oy)) in enumerate(zip(cum_t, cum_off)):
                                self._circles_coat[k_idx].append((cx + ox, cy + oy, r0 + tk))

        # 2D irregular pores
        if pores_2d:
            self.has_void = True
            for p in pores_2d:
                for sh in shifts_2d:
                    poly = p.world_polygon(n_pts=96, shift=sh)
                    bmin = poly.min(axis=0)
                    bmax = poly.max(axis=0)
                    if bmax[0] < lo[0] or bmin[0] > hi[0] or bmax[1] < lo[1] or bmin[1] > hi[1]:
                        continue
                    self._pores_2d.append((poly, bmin, bmax))

    def _build_3d_source(self, source: Any, domain: Any) -> None:
        dom_min = self.origin
        dom_max = self.origin + self.dims
        dom_shifts = list(domain.get_periodic_shifts(include_zero=True))
        coating: Optional[CoatingSpec] = getattr(source, "coating", None)
        cum_t = self._register_coating_spec(coating)
        total_coat = coating.total_thickness if coating is not None else 0.0

        # A. LaminateRVE3D
        if hasattr(source, "plies") and hasattr(source, "fibers") and hasattr(source, "delamination_z_planes"):
            lam_fibers = getattr(source, "fibers", []) or []
            if lam_fibers:
                self.has_fiber = True
                for lf in lam_fibers:
                    segs = lf.tiled_segments(domain)
                    d_unit = np.asarray(lf.direction, dtype=np.float64)
                    d_unit = d_unit / float(np.linalg.norm(d_unit))
                    rad = float(lf.radius)
                    for p0, p1 in segs:
                        bmin = np.minimum(p0, p1) - rad
                        bmax = np.maximum(p0, p1) + rad
                        if np.any(bmax < dom_min) or np.any(bmin > dom_max):
                            continue
                        self._lam_fibers_3d.append((p0, d_unit, rad, bmin, bmax))

            # Finite-thickness interlaminar voids
            inter_voids = getattr(source, "interlaminar_voids", []) or []
            lx, ly = float(self.dims[0]), float(self.dims[1])
            lz = float(self.dims[2])
            for vspec in inter_voids:
                if vspec.mode != "finite_thickness_void":
                    continue
                self.has_void = True
                z_plane = float(source.delamination_z_planes[vspec.interface_index])
                is_wrap = bool(source.periodic_z) and (vspec.interface_index == len(source.plies) - 1)
                z_shifts = (0.0, lz) if is_wrap else (0.0,)
                cx0 = float(vspec.center_xy[0]) % lx
                cy0 = float(vspec.center_xy[1]) % ly
                rx, ry = vspec.semi_axes_xy
                rz = 0.5 * float(vspec.thickness)
                ang_rad = math.radians(float(vspec.angle_deg))
                ca, sa = math.cos(ang_rad), math.sin(ang_rad)

                if vspec.shape == "nurbs":
                    from fiber_matrix.meshing.laminate_mesher_3d import _build_nurbs_pancake_shape

                    shape = _build_nurbs_pancake_shape(vspec)
                    mesh = SurfaceCollisionMesh(shape, num_u=18, num_v=28)
                    R_v = np.array(
                        [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]],
                        dtype=np.float64,
                    )
                    for ix in (-1, 0, 1):
                        for iy in (-1, 0, 1):
                            for zs in z_shifts:
                                pos = np.array([cx0 + ix * lx, cy0 + iy * ly, z_plane + zs], dtype=np.float64)
                                wverts = mesh.vertices @ R_v.T + pos[np.newaxis, :]
                                bmin = wverts.min(axis=0)
                                bmax = wverts.max(axis=0)
                                if np.any(bmax < dom_min) or np.any(bmin > dom_max):
                                    continue
                                self._voids_nurbs.append((mesh, pos, R_v, bmin, bmax))
                else:
                    r_xy_max = max(rx, ry) if vspec.shape != "rectangle" else math.hypot(rx, ry)
                    for ix in (-1, 0, 1):
                        for iy in (-1, 0, 1):
                            for zs in z_shifts:
                                cx = cx0 + ix * lx
                                cy = cy0 + iy * ly
                                cz = z_plane + zs
                                bmin = np.array([cx - r_xy_max, cy - r_xy_max, cz - rz], dtype=np.float64)
                                bmax = np.array([cx + r_xy_max, cy + r_xy_max, cz + rz], dtype=np.float64)
                                if np.any(bmax < dom_min) or np.any(bmin > dom_max):
                                    continue
                                self._lam_voids_analytic.append(
                                    {
                                        "shape": vspec.shape,
                                        "center": np.array([cx, cy, cz], dtype=np.float64),
                                        "semi": (rx, ry, rz),
                                        "ca": ca,
                                        "sa": sa,
                                        "bmin": bmin,
                                        "bmax": bmax,
                                    }
                                )
            return

        # B. 3D Cylinders (DeformableCylinderRVE3D, HybridRVE3D)
        cylinders = getattr(source, "cylinders", []) or []
        if cylinders:
            self.has_fiber = True
            # Determine shifts covering tilted continuous fibers too
            from fiber_matrix.generation.cylinder_packing_3d import _compute_cylinder_periodic_shifts

            cyl_shifts = _compute_cylinder_periodic_shifts(cylinders, domain)
            # Combine with standard domain shifts
            all_shifts = list(dom_shifts)
            for s_vec in cyl_shifts:
                if not any(float(np.linalg.norm(s_vec - prev)) <= 1e-9 for prev in all_shifts):
                    all_shifts.append(s_vec)

            for cyl in cylinders:
                r_core = float(cyl.radius)
                r_outer = r_core + total_coat
                n_samp = max(4 * cyl.beam.num_elements + 1, 33)
                if cyl.continuous:
                    pad = max(3.0 * r_outer, 0.25 * float(self.dims[2]))
                    pts_base, tans_base = cyl.get_extended_centerline_points_and_tangents(
                        pad_length=pad,
                        n_samples=n_samp,
                        z_periodic=bool(domain.periodic_axes[2]),
                    )
                else:
                    s_grid = np.linspace(0.0, cyl.length, n_samp, dtype=np.float64)
                    pts_base = cyl.get_centerline_points(s_grid)
                    tans_base = cyl.get_centerline_tangents(s_grid)

                # For coating: if combine_layers_in_group, keep only outermost cumulative thickness
                eff_cum_t = (
                    (cum_t[-1],)
                    if (coating is not None and coating.combine_layers_in_group)
                    else cum_t
                )

                for sh in all_shifts:
                    pts_img = pts_base + sh[np.newaxis, :]
                    bmin = pts_img.min(axis=0) - r_outer
                    bmax = pts_img.max(axis=0) + r_outer
                    if np.any(bmax < dom_min) or np.any(bmin > dom_max):
                        continue
                    self._cylinders_3d.append(
                        (pts_img, tans_base, r_core, eff_cum_t, bool(cyl.continuous), bmin, bmax)
                    )

        # C. 3D Rigid NURBS Particles (RigidNURBSPackingRVE3D, HybridRVE3D)
        particles = getattr(source, "particles", []) or []
        if particles:
            self.has_particle = True
            n_coat_groups = len(self.coating_layers)
            self._particle_coats_nurbs = [[] for _ in range(n_coat_groups)]
            eff_cum_t = (
                (cum_t[-1],)
                if (coating is not None and coating.combine_layers_in_group)
                else cum_t
            )
            for p in particles:
                mesh_core = SurfaceCollisionMesh(p.shape, num_u=20, num_v=30)
                R_p = p.rotation_matrix()
                coat_meshes = [
                    SurfaceCollisionMesh(offset_closed_nurbs_shape(p.shape, tk), num_u=20, num_v=30)
                    for tk in eff_cum_t
                ]
                for sh in dom_shifts:
                    pos = p.position + sh
                    wverts = mesh_core.vertices @ R_p.T + pos[np.newaxis, :]
                    bmin = wverts.min(axis=0)
                    bmax = wverts.max(axis=0)
                    bmin_env = bmin - total_coat
                    bmax_env = bmax + total_coat
                    if np.any(bmax_env < dom_min) or np.any(bmin_env > dom_max):
                        continue
                    self._particles_nurbs.append((mesh_core, pos, R_p, bmin, bmax))
                    for k_idx, cm in enumerate(coat_meshes):
                        cwv = cm.vertices @ R_p.T + pos[np.newaxis, :]
                        self._particle_coats_nurbs[k_idx].append(
                            (cm, pos, R_p, cwv.min(axis=0), cwv.max(axis=0))
                        )

        # D. 3D NURBS Voids (VoidPackingRVE3D, HybridRVE3D, DeformableCylinderRVE3D.voids, etc.)
        voids = getattr(source, "voids", []) or []
        if voids:
            self.has_void = True
            for v in voids:
                mesh_v = SurfaceCollisionMesh(v.shape, num_u=20, num_v=30)
                R_v = v.rotation_matrix()
                for sh in dom_shifts:
                    pos = v.position + sh
                    wverts = mesh_v.vertices @ R_v.T + pos[np.newaxis, :]
                    bmin = wverts.min(axis=0)
                    bmax = wverts.max(axis=0)
                    if np.any(bmax < dom_min) or np.any(bmin > dom_max):
                        continue
                    self._voids_nurbs.append((mesh_v, pos, R_v, bmin, bmax))

    def build_phase_schema(self) -> Tuple[Dict[int, str], List[Tuple[int, str]]]:
        """Return ``(phase_map, ordered_phases)`` for all phases present in the scene."""
        ordered: List[Tuple[int, str]] = [(PHASE_MATRIX, "matrix")]
        if self.has_fiber:
            ordered.append((PHASE_FIBER, "fiber"))
        if self.has_particle:
            ordered.append((PHASE_PARTICLE, "particle"))
        for pid, pname in self.coating_layers:
            ordered.append((pid, pname))
        if self.has_void:
            ordered.append((PHASE_VOID, "void"))
        phase_map = {pid: pname for pid, pname in ordered}
        return phase_map, ordered

    def evaluate_signed_distances(
        self, pts: np.ndarray, margin: float, *, inside_only: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
        """Evaluate signed distances for all present phases and local fiber tangents.

        Returns
        -------
        Tuple
            ``(sd_void, sd_fiber, sd_particle, sd_coats, fiber_tangents)``
            where each ``sd_*`` has shape ``(N,)`` (``< 0`` inside, ``> 0`` outside)
            and ``fiber_tangents`` has shape ``(N, 3)``.
        """
        n = pts.shape[0]
        sd_void = np.full(n, np.inf, dtype=np.float64)
        sd_fiber = np.full(n, np.inf, dtype=np.float64)
        sd_particle = np.full(n, np.inf, dtype=np.float64)
        sd_coats = [np.full(n, np.inf, dtype=np.float64) for _ in self.coating_layers]
        fiber_tans = np.zeros((n, 3), dtype=np.float64)

        if n == 0:
            return sd_void, sd_fiber, sd_particle, sd_coats, fiber_tans

        pad = float(margin)

        # 1. 2D Circular Fibers & Coatings
        if self._circles_core:
            px = pts[:, 0]
            py = pts[:, 1]
            c_arr = np.asarray(self._circles_core, dtype=np.float64)  # (C, 3)
            # Vectorized chunked distance
            chunk = 8192
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                dx = px[s:e, np.newaxis] - c_arr[np.newaxis, :, 0]
                dy = py[s:e, np.newaxis] - c_arr[np.newaxis, :, 1]
                d = np.hypot(dx, dy) - c_arr[np.newaxis, :, 2]
                sd_fiber[s:e] = np.minimum(sd_fiber[s:e], np.min(d, axis=1))
            fiber_tans[:, 2] = 1.0

            for k_idx, clist in enumerate(self._circles_coat):
                if not clist:
                    continue
                k_arr = np.asarray(clist, dtype=np.float64)
                for s in range(0, n, chunk):
                    e = min(s + chunk, n)
                    dx = px[s:e, np.newaxis] - k_arr[np.newaxis, :, 0]
                    dy = py[s:e, np.newaxis] - k_arr[np.newaxis, :, 1]
                    d = np.hypot(dx, dy) - k_arr[np.newaxis, :, 2]
                    sd_coats[k_idx][s:e] = np.minimum(sd_coats[k_idx][s:e], np.min(d, axis=1))

        # 2. 2D Shaped Fibers (including hollow tubular lumen as void)
        if self._shaped_2d:
            pts_2d = pts[:, :2]
            fiber_tans[:, 2] = 1.0
            for poly_out, poly_in, bmin, bmax in self._shaped_2d:
                mask = (
                    (pts_2d[:, 0] >= bmin[0] - pad)
                    & (pts_2d[:, 0] <= bmax[0] + pad)
                    & (pts_2d[:, 1] >= bmin[1] - pad)
                    & (pts_2d[:, 1] <= bmax[1] + pad)
                )
                if not np.any(mask):
                    continue
                idx = np.flatnonzero(mask)
                sd_o = _polygon_signed_distance_batch(pts_2d[idx], poly_out)
                if poly_in is not None:
                    sd_i = _polygon_signed_distance_batch(pts_2d[idx], poly_in)
                    sd_wall = np.maximum(sd_o, -sd_i)
                    sd_fiber[idx] = np.minimum(sd_fiber[idx], sd_wall)
                    sd_void[idx] = np.minimum(sd_void[idx], sd_i)
                else:
                    sd_fiber[idx] = np.minimum(sd_fiber[idx], sd_o)

        # 3. 2D Pores
        if self._pores_2d:
            pts_2d = pts[:, :2]
            for poly, bmin, bmax in self._pores_2d:
                mask = (
                    (pts_2d[:, 0] >= bmin[0] - pad)
                    & (pts_2d[:, 0] <= bmax[0] + pad)
                    & (pts_2d[:, 1] >= bmin[1] - pad)
                    & (pts_2d[:, 1] <= bmax[1] + pad)
                )
                if not np.any(mask):
                    continue
                idx = np.flatnonzero(mask)
                sd_p = _polygon_signed_distance_batch(pts_2d[idx], poly)
                sd_void[idx] = np.minimum(sd_void[idx], sd_p)

        # 4. 3D Laminate Straight Fibers
        if self._lam_fibers_3d:
            for p0, d_unit, rad, bmin, bmax in self._lam_fibers_3d:
                mask = (
                    (pts[:, 0] >= bmin[0] - pad)
                    & (pts[:, 0] <= bmax[0] + pad)
                    & (pts[:, 1] >= bmin[1] - pad)
                    & (pts[:, 1] <= bmax[1] + pad)
                    & (pts[:, 2] >= bmin[2] - pad)
                    & (pts[:, 2] <= bmax[2] + pad)
                )
                if not np.any(mask):
                    continue
                idx = np.flatnonzero(mask)
                rel = pts[idx] - p0[np.newaxis, :]
                proj = rel @ d_unit
                perp = rel - proj[:, np.newaxis] * d_unit[np.newaxis, :]
                sd_c = np.linalg.norm(perp, axis=1) - rad
                better = sd_c < sd_fiber[idx]
                if np.any(better):
                    upd = idx[better]
                    sd_fiber[upd] = sd_c[better]
                    fiber_tans[upd] = d_unit

        # 5. 3D Laminate Analytic Finite-Thickness Voids
        if self._lam_voids_analytic:
            for vinfo in self._lam_voids_analytic:
                bmin = vinfo["bmin"]
                bmax = vinfo["bmax"]
                mask = (
                    (pts[:, 0] >= bmin[0] - pad)
                    & (pts[:, 0] <= bmax[0] + pad)
                    & (pts[:, 1] >= bmin[1] - pad)
                    & (pts[:, 1] <= bmax[1] + pad)
                    & (pts[:, 2] >= bmin[2] - pad)
                    & (pts[:, 2] <= bmax[2] + pad)
                )
                if not np.any(mask):
                    continue
                idx = np.flatnonzero(mask)
                rel = pts[idx] - vinfo["center"][np.newaxis, :]
                ca, sa = vinfo["ca"], vinfo["sa"]
                rx, ry, rz = vinfo["semi"]
                u = ca * rel[:, 0] + sa * rel[:, 1]
                v = -sa * rel[:, 0] + ca * rel[:, 1]
                w = rel[:, 2]
                if vinfo["shape"] == "rectangle":
                    qx = np.abs(u) - rx
                    qy = np.abs(v) - ry
                    qz = np.abs(w) - rz
                    out_d = np.sqrt(
                        np.maximum(qx, 0.0) ** 2
                        + np.maximum(qy, 0.0) ** 2
                        + np.maximum(qz, 0.0) ** 2
                    )
                    in_d = np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
                    sd_v = out_d + in_d
                else:
                    # Oblate ellipsoid: exact inside/outside via F(x) = ||(u/rx, v/ry, w/rz)|| - 1,
                    # conservative distance bound = (r_norm - 1) * min(rx, ry, rz) so Stage-1
                    # never misses any boundary voxel!
                    r_norm = np.sqrt((u / rx) ** 2 + (v / ry) ** 2 + (w / rz) ** 2)
                    sd_v = (r_norm - 1.0) * min(rx, ry, rz)
                sd_void[idx] = np.minimum(sd_void[idx], sd_v)

        # 6. 3D Curved Deformable Cylinders (+ Coaxial Coatings)
        if self._cylinders_3d:
            for poly, tans, r_core, eff_cum_t, is_cont, bmin, bmax in self._cylinders_3d:
                mask = (
                    (pts[:, 0] >= bmin[0] - pad)
                    & (pts[:, 0] <= bmax[0] + pad)
                    & (pts[:, 1] >= bmin[1] - pad)
                    & (pts[:, 1] <= bmax[1] + pad)
                    & (pts[:, 2] >= bmin[2] - pad)
                    & (pts[:, 2] <= bmax[2] + pad)
                )
                if not np.any(mask):
                    continue
                idx = np.flatnonzero(mask)
                q = pts[idx]
                sd_c, t_c = _polyline_flat_capped_sd_and_tangent(
                    q, poly, tans, r_core, is_continuous=is_cont
                )
                better = sd_c < sd_fiber[idx]
                if np.any(better):
                    upd = idx[better]
                    sd_fiber[upd] = sd_c[better]
                    fiber_tans[upd] = t_c[better]
                for k_idx, tk in enumerate(eff_cum_t):
                    sd_ck, _ = _polyline_flat_capped_sd_and_tangent(
                        q, poly, tans, r_core + tk, is_continuous=is_cont
                    )
                    sd_coats[k_idx][idx] = np.minimum(sd_coats[k_idx][idx], sd_ck)

        # 7. 3D NURBS Particles & Normal-Offset Particle Coatings
        if self._particles_nurbs:
            for mesh, pos, R_p, bmin, bmax in self._particles_nurbs:
                mask = (
                    (pts[:, 0] >= bmin[0] - pad)
                    & (pts[:, 0] <= bmax[0] + pad)
                    & (pts[:, 1] >= bmin[1] - pad)
                    & (pts[:, 1] <= bmax[1] + pad)
                    & (pts[:, 2] >= bmin[2] - pad)
                    & (pts[:, 2] <= bmax[2] + pad)
                )
                if not np.any(mask):
                    continue
                idx = np.flatnonzero(mask)
                q_loc = (pts[idx] - pos[np.newaxis, :]) @ R_p
                if inside_only:
                    ins = _nurbs_inside_mask_fast(mesh, q_loc)
                    if np.any(ins):
                        sd_particle[idx[ins]] = -1.0
                else:
                    active, sdist, _, _ = mesh.query_signed_distance(q_loc, margin=max(pad, 1e-12))
                    if np.any(active):
                        upd = idx[active]
                        sd_particle[upd] = np.minimum(sd_particle[upd], sdist[active])

            for k_idx, cm_list in enumerate(self._particle_coats_nurbs):
                for cm, pos, R_p, bmin, bmax in cm_list:
                    mask = (
                        (pts[:, 0] >= bmin[0] - pad)
                        & (pts[:, 0] <= bmax[0] + pad)
                        & (pts[:, 1] >= bmin[1] - pad)
                        & (pts[:, 1] <= bmax[1] + pad)
                        & (pts[:, 2] >= bmin[2] - pad)
                        & (pts[:, 2] <= bmax[2] + pad)
                    )
                    if not np.any(mask):
                        continue
                    idx = np.flatnonzero(mask)
                    q_loc = (pts[idx] - pos[np.newaxis, :]) @ R_p
                    if inside_only:
                        ins = _nurbs_inside_mask_fast(cm, q_loc)
                        if np.any(ins):
                            sd_coats[k_idx][idx[ins]] = -1.0
                    else:
                        active, sdist, _, _ = cm.query_signed_distance(q_loc, margin=max(pad, 1e-12))
                        if np.any(active):
                            upd = idx[active]
                            sd_coats[k_idx][upd] = np.minimum(sd_coats[k_idx][upd], sdist[active])

        # 8. 3D NURBS Voids
        if self._voids_nurbs:
            for mesh, pos, R_v, bmin, bmax in self._voids_nurbs:
                mask = (
                    (pts[:, 0] >= bmin[0] - pad)
                    & (pts[:, 0] <= bmax[0] + pad)
                    & (pts[:, 1] >= bmin[1] - pad)
                    & (pts[:, 1] <= bmax[1] + pad)
                    & (pts[:, 2] >= bmin[2] - pad)
                    & (pts[:, 2] <= bmax[2] + pad)
                )
                if not np.any(mask):
                    continue
                idx = np.flatnonzero(mask)
                q_loc = (pts[idx] - pos[np.newaxis, :]) @ R_v
                if inside_only:
                    ins = _nurbs_inside_mask_fast(mesh, q_loc)
                    if np.any(ins):
                        sd_void[idx[ins]] = -1.0
                else:
                    active, sdist, _, _ = mesh.query_signed_distance(q_loc, margin=max(pad, 1e-12))
                    if np.any(active):
                        upd = idx[active]
                        sd_void[upd] = np.minimum(sd_void[upd], sdist[active])

        return sd_void, sd_fiber, sd_particle, sd_coats, fiber_tans

    def classify_points(
        self,
        sd_void: np.ndarray,
        sd_fiber: np.ndarray,
        sd_particle: np.ndarray,
        sd_coats: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Assign each point its exact phase ID following strict precedence:

        ``Fiber / Particle > Interphase (inner -> outer) > Void > Matrix``.

        Voids subtract only from the matrix (leaving solid fibers, particles,
        and interphases intact; hollow fiber lumens remain ``PHASE_VOID``
        because ``sd_fiber > 0`` inside the lumen).
        """
        n = sd_void.shape[0]
        pids = np.full(n, PHASE_MATRIX, dtype=np.int32)
        assigned = np.zeros(n, dtype=bool)

        if self.has_fiber and self.has_particle:
            in_f = sd_fiber <= 0.0
            in_p = sd_particle <= 0.0
            both = in_f & in_p
            only_f = in_f & (~in_p)
            only_p = in_p & (~in_f)
            pids[only_f] = PHASE_FIBER
            pids[only_p] = PHASE_PARTICLE
            if np.any(both):
                prefer_f = sd_fiber[both] <= sd_particle[both]
                b_idx = np.flatnonzero(both)
                pids[b_idx[prefer_f]] = PHASE_FIBER
                pids[b_idx[~prefer_f]] = PHASE_PARTICLE
            assigned |= in_f | in_p
        elif self.has_fiber:
            m = sd_fiber <= 0.0
            pids[m] = PHASE_FIBER
            assigned |= m
        elif self.has_particle:
            m = sd_particle <= 0.0
            pids[m] = PHASE_PARTICLE
            assigned |= m

        # Interphase layers ordered innermost -> outermost
        for (coat_pid, _), sd_c in zip(self.coating_layers, sd_coats):
            m = (~assigned) & (sd_c <= 0.0)
            pids[m] = coat_pid
            assigned |= m

        # Voids carve only the remaining matrix
        if self.has_void:
            m = (~assigned) & (sd_void <= 0.0)
            pids[m] = PHASE_VOID
            assigned |= m

        return pids


# ---------------------------------------------------------------------------
# Public Rasterizer: rasterize_rve_voxels
# ---------------------------------------------------------------------------


def rasterize_rve_voxels(
    source: Any,
    resolution: Union[Tuple[int, int], Tuple[int, int, int]],
    *,
    subsampling: int = 4,
    thickness: float = 1.0,
) -> VoxelGridResult:
    """Rasterize a 2D or 3D RVE onto a cell-centered periodic ``(Nx, Ny, Nz)`` voxel grid.

    Uses a two-stage fast algorithm:
    1. Evaluates signed distances at all voxel centers; voxels strictly deeper
       than half a voxel diagonal from every phase interface receive exact ``1.0``
       volume fraction immediately.
    2. Composite boundary voxels within half a voxel diagonal of any phase
       interface are evaluated on a uniform ``S x S x S`` (or ``S x S x 1`` for
       2D sources) sub-voxel quadrature stencil, yielding composite phase volume
       fractions summing to ``1.0`` everywhere and nematic-sign-aligned averaged
       local fiber tangent vectors.
    """
    if isinstance(resolution, (str, bytes)):
        raise ValueError("resolution must be a 2-tuple (Nx, Ny) or 3-tuple (Nx, Ny, Nz).")
    res_seq = tuple(resolution)
    if len(res_seq) == 2:
        nx, ny, nz = int(res_seq[0]), int(res_seq[1]), 1
    elif len(res_seq) == 3:
        nx, ny, nz = int(res_seq[0]), int(res_seq[1]), int(res_seq[2])
    else:
        raise ValueError(f"resolution must have length 2 or 3, got {len(res_seq)}.")
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError(f"All resolution dimensions must be >= 1, got {(nx, ny, nz)}.")

    if isinstance(subsampling, bool) or not isinstance(subsampling, (int, np.integer)):
        raise ValueError(f"subsampling must be an integer >= 1, got {subsampling!r}.")
    sub = int(subsampling)
    if sub < 1:
        raise ValueError(f"subsampling must be >= 1, got {sub}.")

    thick_val = float(thickness)
    if not math.isfinite(thick_val) or thick_val <= 0.0:
        raise ValueError(f"thickness must be strictly positive and finite, got {thickness!r}.")

    scene = _SceneEvaluator(source, thickness=thick_val)
    phase_map, ordered_phases = scene.build_phase_schema()
    n_phases = len(ordered_phases)
    pid_to_slot = {pid: slot for slot, (pid, _) in enumerate(ordered_phases)}
    slot_to_pid = np.array([pid for pid, _ in ordered_phases], dtype=np.int32)

    origin = scene.origin
    dims = scene.dims
    spacing = dims / np.array([nx, ny, nz], dtype=np.float64)

    # Cell-centered periodic coordinates
    xs = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * spacing[0]
    ys = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * spacing[1]
    zs = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * spacing[2]

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    centers = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    n_vox = centers.shape[0]

    # Half-voxel diagonal (exact 2D diagonal for z-invariant 2D sources)
    if scene.is_2d:
        h_diag = 0.5 * math.hypot(float(spacing[0]), float(spacing[1]))
    else:
        h_diag = 0.5 * math.sqrt(
            float(spacing[0] ** 2 + spacing[1] ** 2 + spacing[2] ** 2)
        )
    # Small safety pad (2%) for floating-point/chordal safety on Stage-1 culling
    stage1_margin = h_diag * 1.02 + 1e-12 * float(np.linalg.norm(dims))

    # Stage 1: Evaluate signed distances at voxel centers
    sd_void, sd_fiber, sd_part, sd_coats, center_tans = scene.evaluate_signed_distances(
        centers, margin=stage1_margin
    )
    center_pids = scene.classify_points(sd_void, sd_fiber, sd_part, sd_coats)

    # Identify boundary voxels (within stage1_margin of ANY active phase interface)
    if sub > 1:
        near_iface = np.zeros(n_vox, dtype=bool)
        if scene.has_void:
            near_iface |= np.abs(sd_void) <= stage1_margin
        if scene.has_fiber:
            near_iface |= np.abs(sd_fiber) <= stage1_margin
        if scene.has_particle:
            near_iface |= np.abs(sd_part) <= stage1_margin
        for sd_c in sd_coats:
            near_iface |= np.abs(sd_c) <= stage1_margin
    else:
        near_iface = np.zeros(n_vox, dtype=bool)

    # Initialize output arrays
    vf_flat = np.zeros((n_phases, n_vox), dtype=np.float64)
    tan_flat = np.zeros((n_vox, 3), dtype=np.float64)
    phase_id_flat = center_pids.copy()

    # Fill pure interior voxels directly
    pure_idx = np.flatnonzero(~near_iface)
    if pure_idx.size > 0:
        for pid, slot in pid_to_slot.items():
            m = center_pids[pure_idx] == pid
            if np.any(m):
                vf_flat[slot, pure_idx[m]] = 1.0
        if scene.has_fiber:
            fib_pure = pure_idx[center_pids[pure_idx] == PHASE_FIBER]
            if fib_pure.size > 0:
                t_raw = center_tans[fib_pure]
                t_norm = np.linalg.norm(t_raw, axis=1, keepdims=True)
                tan_flat[fib_pure] = np.where(
                    t_norm > 1e-12, t_raw / np.maximum(t_norm, 1e-12), 0.0
                )

    # Stage 2: Sub-voxel volume averaging on boundary voxels
    bnd_idx = np.flatnonzero(near_iface)
    if bnd_idx.size > 0:
        sub_z = 1 if scene.is_2d else sub
        ox = ((np.arange(sub, dtype=np.float64) + 0.5) / float(sub) - 0.5) * spacing[0]
        oy = ((np.arange(sub, dtype=np.float64) + 0.5) / float(sub) - 0.5) * spacing[1]
        oz = ((np.arange(sub_z, dtype=np.float64) + 0.5) / float(sub_z) - 0.5) * spacing[2]
        sox, soy, soz = np.meshgrid(ox, oy, oz, indexing="ij")
        sub_offsets = np.column_stack((sox.ravel(), soy.ravel(), soz.ravel()))  # (M_sub, 3)
        m_sub = sub_offsets.shape[0]
        inv_m_sub = 1.0 / float(m_sub)

        # Process boundary voxels in bounded-memory chunks
        vox_chunk = max(1, 32768 // m_sub)
        for s in range(0, bnd_idx.size, vox_chunk):
            e = min(s + vox_chunk, bnd_idx.size)
            c_idx = bnd_idx[s:e]
            n_b = c_idx.size
            q_pts = (
                centers[c_idx, np.newaxis, :] + sub_offsets[np.newaxis, :, :]
            ).reshape(n_b * m_sub, 3)

            sv, sf, sp, sc, st = scene.evaluate_signed_distances(
                q_pts, margin=0.0, inside_only=True
            )
            q_pids = scene.classify_points(sv, sf, sp, sc).reshape(n_b, m_sub)

            # Accumulate exact phase fractions
            for pid, slot in pid_to_slot.items():
                vf_flat[slot, c_idx] = np.sum(q_pids == pid, axis=1) * inv_m_sub

            # Guarantee exact unit partition sum (<= 1e-15 error)
            if n_phases > 1:
                non_mat_sum = np.sum(vf_flat[1:, c_idx], axis=0)
                vf_flat[0, c_idx] = np.clip(1.0 - non_mat_sum, 0.0, 1.0)

            # Dominant phase ID (argmax over phase fractions)
            best_slots = np.argmax(vf_flat[:, c_idx], axis=0)
            phase_id_flat[c_idx] = slot_to_pid[best_slots]

            # Nematic tangent sign alignment and averaging for fiber-containing voxels
            if scene.has_fiber:
                fib_mask = q_pids == PHASE_FIBER  # (n_b, m_sub)
                has_fib = np.any(fib_mask, axis=1)
                if np.any(has_fib):
                    st_3d = st.reshape(n_b, m_sub, 3)
                    hf_local = np.flatnonzero(has_fib)
                    for loc in hf_local:
                        t_samples = st_3d[loc, fib_mask[loc]]  # (K, 3)
                        t_ref = t_samples[0]
                        dots = t_samples @ t_ref
                        aligned = np.where(dots[:, np.newaxis] < 0.0, -t_samples, t_samples)
                        t_mean = np.mean(aligned, axis=0)
                        t_len = float(np.linalg.norm(t_mean))
                        if t_len > 1e-12:
                            tan_flat[c_idx[loc]] = t_mean / t_len
                        else:
                            ref_len = float(np.linalg.norm(t_ref))
                            tan_flat[c_idx[loc]] = t_ref / ref_len if ref_len > 1e-12 else 0.0

    shape_3d = (nx, ny, nz)
    phase_id_3d = phase_id_flat.reshape(shape_3d)
    phase_fractions: Dict[str, np.ndarray] = {
        pname: vf_flat[slot].reshape(shape_3d).copy()
        for slot, (_, pname) in enumerate(ordered_phases)
    }
    tangent_3d = tan_flat.reshape((nx, ny, nz, 3))

    return VoxelGridResult(
        shape=shape_3d,
        origin=origin.copy(),
        spacing=spacing.copy(),
        periodic_axes=scene.periodic_axes,
        phase_id=phase_id_3d,
        phase_fractions=phase_fractions,
        tangent_vectors=tangent_3d,
        phase_map=phase_map,
    )


# ---------------------------------------------------------------------------
# Format Exporters & Round-Trip Loaders: .npy, HDF5, .vti
# ---------------------------------------------------------------------------


def _metadata_npz_path(npy_path: Path) -> Path:
    return npy_path.with_name(f"{npy_path.stem}_metadata.npz")


def save_voxel_npy(grid: VoxelGridResult, path: Union[str, Path]) -> Path:
    """Save ``phase_id`` directly to ``<path>`` (``.npy``) plus lossless ``<stem>_metadata.npz``."""
    out_path = Path(path)
    if out_path.suffix.lower() != ".npy":
        out_path = out_path.with_suffix(".npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(out_path, np.asarray(grid.phase_id, dtype=np.int32))

    meta_path = _metadata_npz_path(out_path)
    payload: Dict[str, Any] = {
        "tangent_vectors": np.asarray(grid.tangent_vectors, dtype=np.float64),
        "origin": np.asarray(grid.origin, dtype=np.float64),
        "spacing": np.asarray(grid.spacing, dtype=np.float64),
        "periodic_axes": np.asarray(grid.periodic_axes, dtype=bool),
        "phase_map_json": np.array(
            json.dumps({str(k): v for k, v in grid.phase_map.items()}, sort_keys=True)
        ),
        "phase_names_json": np.array(json.dumps(list(grid.phase_fractions.keys()))),
    }
    for pname, arr in grid.phase_fractions.items():
        payload[f"vf_{pname}"] = np.asarray(arr, dtype=np.float64)
    np.savez(meta_path, **payload)
    return out_path


def load_voxel_npy(path: Union[str, Path]) -> VoxelGridResult:
    """Load a ``.npy`` voxel grid and companion ``<stem>_metadata.npz`` losslessly."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Voxel .npy file does not exist: {in_path}")
    phase_id = np.asarray(np.load(in_path), dtype=np.int32)
    if phase_id.ndim == 2:
        phase_id = phase_id[:, :, np.newaxis]
    if phase_id.ndim != 3:
        raise ValueError(f"Expected 3D phase_id array in {in_path}, got shape {phase_id.shape}.")
    shape = (int(phase_id.shape[0]), int(phase_id.shape[1]), int(phase_id.shape[2]))

    meta_path = _metadata_npz_path(in_path)
    if meta_path.is_file():
        with np.load(meta_path, allow_pickle=False) as meta:
            tangent_vectors = np.asarray(meta["tangent_vectors"], dtype=np.float64)
            origin = np.asarray(meta["origin"], dtype=np.float64)
            spacing = np.asarray(meta["spacing"], dtype=np.float64)
            p_axes_arr = np.asarray(meta["periodic_axes"], dtype=bool).ravel()
            periodic_axes = (bool(p_axes_arr[0]), bool(p_axes_arr[1]), bool(p_axes_arr[2]))
            raw_pm = json.loads(str(meta["phase_map_json"].item()))
            phase_map = {int(k): str(v) for k, v in raw_pm.items()}
            if "phase_names_json" in meta:
                phase_names = [str(x) for x in json.loads(str(meta["phase_names_json"].item()))]
            else:
                phase_names = [k[3:] for k in meta.files if k.startswith("vf_")]
            phase_fractions = {
                pname: np.asarray(meta[f"vf_{pname}"], dtype=np.float64)
                for pname in phase_names
            }
        return VoxelGridResult(
            shape=shape,
            origin=origin,
            spacing=spacing,
            periodic_axes=periodic_axes,
            phase_id=phase_id,
            phase_fractions=phase_fractions,
            tangent_vectors=tangent_vectors,
            phase_map=phase_map,
        )

    # Graceful fallback if companion metadata sidecar is absent
    unique_ids = sorted(int(x) for x in np.unique(phase_id))
    phase_map = {
        pid: _DEFAULT_PHASE_NAMES.get(pid, f"phase_{pid}") for pid in unique_ids
    }
    phase_fractions = {
        pname: (phase_id == pid).astype(np.float64) for pid, pname in phase_map.items()
    }
    return VoxelGridResult(
        shape=shape,
        origin=np.zeros(3, dtype=np.float64),
        spacing=np.ones(3, dtype=np.float64),
        periodic_axes=(True, True, True),
        phase_id=phase_id,
        phase_fractions=phase_fractions,
        tangent_vectors=np.zeros((*shape, 3), dtype=np.float64),
        phase_map=phase_map,
    )


def save_voxel_hdf5(grid: VoxelGridResult, path: Union[str, Path]) -> Path:
    """Save ``VoxelGridResult`` losslessly to an HDF5 (``.h5`` / ``.hdf5``) file."""
    out_path = Path(path)
    root_attrs: Dict[str, Any] = {
        "origin": np.asarray(grid.origin, dtype=np.float64),
        "spacing": np.asarray(grid.spacing, dtype=np.float64),
        "shape": np.asarray(grid.shape, dtype=np.int64),
        "periodic_axes": np.asarray(grid.periodic_axes, dtype=np.uint8),
        "phase_map": json.dumps({str(k): v for k, v in grid.phase_map.items()}, sort_keys=True),
        "phase_order": json.dumps(list(grid.phase_fractions.keys())),
    }
    datasets = {
        "phase_id": np.asarray(grid.phase_id, dtype=np.int32),
        "tangent_vectors": np.asarray(grid.tangent_vectors, dtype=np.float64),
    }
    subgroups = {
        "phase_fractions": {
            pname: np.asarray(arr, dtype=np.float64)
            for pname, arr in grid.phase_fractions.items()
        }
    }
    return _write_hdf5_structured(
        out_path, datasets=datasets, root_attrs=root_attrs, subgroups=subgroups
    )


def load_voxel_hdf5(path: Union[str, Path]) -> VoxelGridResult:
    """Load ``VoxelGridResult`` losslessly from an HDF5 (``.h5`` / ``.hdf5``) file."""
    root = _read_hdf5_structured(path)
    attrs = root["attrs"]
    children = root["children"]

    phase_id = np.asarray(children["phase_id"]["data"], dtype=np.int32)
    tangent_vectors = np.asarray(children["tangent_vectors"]["data"], dtype=np.float64)
    shape_arr = np.asarray(attrs["shape"], dtype=np.int64).ravel()
    shape = (int(shape_arr[0]), int(shape_arr[1]), int(shape_arr[2]))
    origin = np.asarray(attrs["origin"], dtype=np.float64).ravel()
    spacing = np.asarray(attrs["spacing"], dtype=np.float64).ravel()
    p_axes_arr = np.asarray(attrs["periodic_axes"]).ravel()
    periodic_axes = (bool(p_axes_arr[0]), bool(p_axes_arr[1]), bool(p_axes_arr[2]))
    raw_pm = json.loads(str(attrs["phase_map"]))
    phase_map = {int(k): str(v) for k, v in raw_pm.items()}

    pf_children = children["phase_fractions"]["children"]
    if "phase_order" in attrs:
        order = [str(x) for x in json.loads(str(attrs["phase_order"]))]
    else:
        order = list(pf_children.keys())
    phase_fractions = {
        pname: np.asarray(pf_children[pname]["data"], dtype=np.float64)
        for pname in order
        if pname in pf_children
    }
    for pname, node in pf_children.items():
        if pname not in phase_fractions:
            phase_fractions[pname] = np.asarray(node["data"], dtype=np.float64)

    return VoxelGridResult(
        shape=shape,
        origin=origin,
        spacing=spacing,
        periodic_axes=periodic_axes,
        phase_id=phase_id,
        phase_fractions=phase_fractions,
        tangent_vectors=tangent_vectors,
        phase_map=phase_map,
    )


# ---------------------------------------------------------------------------
# Pure-Python VTK XML ImageData (.vti) Writer & Reader (Zero vtk Dependency)
# ---------------------------------------------------------------------------


def _vti_encode_data_array(arr_1d: np.ndarray, encoding: Literal["binary", "ascii"]) -> str:
    if encoding == "binary":
        raw = np.ascontiguousarray(arr_1d).tobytes()
        header = struct.pack("<I", len(raw))
        return base64.b64encode(header + raw).decode("ascii")
    if encoding == "ascii":
        if np.issubdtype(arr_1d.dtype, np.integer):
            return " ".join(str(int(x)) for x in arr_1d)
        return " ".join(f"{float(x):.17g}" for x in arr_1d)
    raise ValueError(f"Unsupported .vti encoding {encoding!r}; expected 'binary' or 'ascii'.")


def _vti_decode_data_array(
    elem: ET.Element, header_type: str = "UInt32"
) -> np.ndarray:
    vtk_type = elem.attrib["type"]
    fmt = elem.attrib.get("format", "ascii").strip().lower()
    dtype_map = {
        "Int32": np.dtype("<i4"),
        "Int64": np.dtype("<i8"),
        "UInt8": np.dtype("<u1"),
        "UInt32": np.dtype("<u4"),
        "Float32": np.dtype("<f4"),
        "Float64": np.dtype("<f8"),
    }
    if vtk_type not in dtype_map:
        raise ValueError(f"Unsupported VTI DataArray type: {vtk_type!r}.")
    dt = dtype_map[vtk_type]
    text = (elem.text or "").strip()

    if fmt == "binary":
        hdr_fmt = "<Q" if header_type == "UInt64" else "<I"
        hdr_size = struct.calcsize(hdr_fmt)
        clean = "".join(text.split())
        # Support both standard combined base64(header + payload) and split base64(header) + base64(payload)
        try:
            decoded = base64.b64decode(clean)
            nbytes = struct.unpack_from(hdr_fmt, decoded, 0)[0]
            payload = decoded[hdr_size : hdr_size + nbytes]
            if len(payload) != nbytes:
                raise ValueError("Payload length mismatch in combined base64 block.")
        except Exception:
            # Handle split header/payload base64 stream (e.g. ParaView/VTK writers)
            hdr_b64_len = ((hdr_size + 2) // 3) * 4
            hdr_bytes = base64.b64decode(clean[:hdr_b64_len])
            nbytes = struct.unpack(hdr_fmt, hdr_bytes)[0]
            payload = base64.b64decode(clean[hdr_b64_len:])[:nbytes]
        return np.frombuffer(payload, dtype=dt).copy()

    if fmt == "ascii":
        if not text:
            return np.empty((0,), dtype=dt)
        return np.fromstring(text, sep=" ", dtype=dt)

    raise ValueError(f"Unsupported VTI DataArray format: {fmt!r}.")


def save_voxel_vti(
    grid: VoxelGridResult,
    path: Union[str, Path],
    *,
    encoding: Literal["binary", "ascii"] = "binary",
) -> Path:
    """Write ``VoxelGridResult`` to a VTK XML ``ImageData`` (``.vti``) file in pure Python.

    All cell data arrays follow VTK's Fortran ``(x fastest, y middle, z slowest)``
    ordering so the file loads directly in ParaView and round-trips losslessly
    via :func:`load_voxel_vti`.
    """
    if encoding not in ("binary", "ascii"):
        raise ValueError(f"encoding must be 'binary' or 'ascii', got {encoding!r}.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = grid.shape
    extent_str = f"0 {nx} 0 {ny} 0 {nz}"
    origin_str = " ".join(f"{float(v):.17g}" for v in grid.origin)
    spacing_str = " ".join(f"{float(v):.17g}" for v in grid.spacing)

    vtk_file = ET.Element(
        "VTKFile",
        {
            "type": "ImageData",
            "version": "1.0",
            "byte_order": "LittleEndian",
            "header_type": "UInt32",
        },
    )
    img_data = ET.SubElement(
        vtk_file,
        "ImageData",
        {
            "WholeExtent": extent_str,
            "Origin": origin_str,
            "Spacing": spacing_str,
        },
    )

    # Standard VTK FieldData for lossless round-trip of periodic_axes and phase_map
    field_data = ET.SubElement(img_data, "FieldData")
    pa_elem = ET.SubElement(
        field_data,
        "DataArray",
        {
            "type": "Int32",
            "Name": "periodic_axes",
            "NumberOfTuples": "3",
            "format": "ascii",
        },
    )
    pa_elem.text = " ".join("1" if b else "0" for b in grid.periodic_axes)

    pm_bytes = json.dumps(
        {str(k): v for k, v in grid.phase_map.items()}, sort_keys=True
    ).encode("utf-8")
    pm_elem = ET.SubElement(
        field_data,
        "DataArray",
        {
            "type": "UInt8",
            "Name": "phase_map_json",
            "NumberOfTuples": str(len(pm_bytes)),
            "format": "ascii",
        },
    )
    pm_elem.text = " ".join(str(b) for b in pm_bytes)

    piece = ET.SubElement(img_data, "Piece", {"Extent": extent_str})
    cell_data = ET.SubElement(
        piece,
        "CellData",
        {"Scalars": "phase_id", "Vectors": "tangent_vectors"},
    )

    # 1. phase_id (Int32, Fortran order)
    pid_flat = np.asarray(grid.phase_id, dtype="<i4").ravel(order="F")
    pid_da = ET.SubElement(
        cell_data,
        "DataArray",
        {"type": "Int32", "Name": "phase_id", "format": encoding},
    )
    pid_da.text = _vti_encode_data_array(pid_flat, encoding)

    # 2. vf_<phase> (Float64, Fortran order)
    for pname, arr in grid.phase_fractions.items():
        vf_flat = np.asarray(arr, dtype="<f8").ravel(order="F")
        vf_da = ET.SubElement(
            cell_data,
            "DataArray",
            {"type": "Float64", "Name": f"vf_{pname}", "format": encoding},
        )
        vf_da.text = _vti_encode_data_array(vf_flat, encoding)

    # 3. tangent_vectors (Float64, 3 components, x fastest, y middle, z slowest)
    tan_ordered = np.ascontiguousarray(
        np.asarray(grid.tangent_vectors, dtype="<f8").transpose(2, 1, 0, 3)
    ).ravel()
    tan_da = ET.SubElement(
        cell_data,
        "DataArray",
        {
            "type": "Float64",
            "Name": "tangent_vectors",
            "NumberOfComponents": "3",
            "format": encoding,
        },
    )
    tan_da.text = _vti_encode_data_array(tan_ordered, encoding)

    ET.indent(vtk_file, space="  ")
    xml_bytes = b'<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(
        vtk_file, encoding="utf-8"
    )
    out_path.write_bytes(xml_bytes)
    return out_path


def load_voxel_vti(path: Union[str, Path]) -> VoxelGridResult:
    """Parse a binary or ASCII VTK XML ``ImageData`` (``.vti``) file into ``VoxelGridResult``."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Voxel .vti file does not exist: {in_path}")

    tree = ET.parse(in_path)
    root = tree.getroot()
    if root.tag != "VTKFile" or root.attrib.get("type") != "ImageData":
        raise ValueError(f"Expected VTKFile type='ImageData' in {in_path}.")
    header_type = root.attrib.get("header_type", "UInt32")

    img_data = root.find("ImageData")
    if img_data is None:
        raise ValueError(f"Missing <ImageData> element in {in_path}.")

    extent = [int(v) for v in img_data.attrib["WholeExtent"].split()]
    if len(extent) != 6:
        raise ValueError(f"Invalid WholeExtent in {in_path}: {extent}.")
    nx = extent[1] - extent[0]
    ny = extent[3] - extent[2]
    nz = extent[5] - extent[4]
    shape = (nx, ny, nz)

    origin = np.array([float(v) for v in img_data.attrib["Origin"].split()], dtype=np.float64)
    spacing = np.array([float(v) for v in img_data.attrib["Spacing"].split()], dtype=np.float64)

    # Read optional FieldData metadata
    periodic_axes: Tuple[bool, bool, bool] = (True, True, True)
    phase_map: Optional[Dict[int, str]] = None
    field_data = img_data.find("FieldData")
    if field_data is not None:
        for da in field_data.findall("DataArray"):
            nm = da.attrib.get("Name", "")
            if nm == "periodic_axes":
                arr = _vti_decode_data_array(da, header_type=header_type)
                if arr.size >= 3:
                    periodic_axes = (bool(arr[0]), bool(arr[1]), bool(arr[2]))
            elif nm == "phase_map_json":
                arr = _vti_decode_data_array(da, header_type=header_type)
                raw = bytes(arr.astype(np.uint8).tolist()).decode("utf-8")
                phase_map = {int(k): str(v) for k, v in json.loads(raw).items()}

    piece = img_data.find("Piece")
    if piece is None:
        raise ValueError(f"Missing <Piece> element in {in_path}.")
    cell_data = piece.find("CellData")
    if cell_data is None:
        raise ValueError(f"Missing <CellData> element in {in_path}.")

    phase_id: Optional[np.ndarray] = None
    phase_fractions: Dict[str, np.ndarray] = {}
    tangent_vectors = np.zeros((nx, ny, nz, 3), dtype=np.float64)

    for da in cell_data.findall("DataArray"):
        nm = da.attrib.get("Name", "")
        raw_1d = _vti_decode_data_array(da, header_type=header_type)
        if nm == "phase_id":
            phase_id = raw_1d.astype(np.int32).reshape(shape, order="F")
        elif nm == "tangent_vectors":
            tangent_vectors = (
                raw_1d.astype(np.float64).reshape((nz, ny, nx, 3)).transpose(2, 1, 0, 3).copy()
            )
        elif nm.startswith("vf_"):
            pname = nm[3:]
            phase_fractions[pname] = raw_1d.astype(np.float64).reshape(shape, order="F")

    if phase_id is None:
        raise ValueError(f"Missing 'phase_id' CellData array in {in_path}.")

    if phase_map is None:
        unique_ids = sorted(int(x) for x in np.unique(phase_id))
        phase_map = {
            pid: _DEFAULT_PHASE_NAMES.get(pid, f"phase_{pid}") for pid in unique_ids
        }

    return VoxelGridResult(
        shape=shape,
        origin=origin,
        spacing=spacing,
        periodic_axes=periodic_axes,
        phase_id=phase_id,
        phase_fractions=phase_fractions,
        tangent_vectors=tangent_vectors,
        phase_map=phase_map,
    )
