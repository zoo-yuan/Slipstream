#!/usr/bin/env python3
"""g1_apollo_map.py -- Apollo split-block hdmap (.bin tile) parser + whole-city merge
for the G1 Apollo micro-pipeline (route r1: .scratch/proposals/g1-apollo-converter-proposal.md).

Schema source (P0, 2026-11-19, data-verified on 7235_huolalalinyi-1588/77431229.bin):
the tiles are protobuf `Map` messages in Apollo's public field numbering
(modules/map/proto/map.proto) with vendor extras (header bbox doubles at 8-11, lane
sample associations at 17/18/20/21/2000/2001, curve points flattened one level):
  Map:      1=header, 2=crosswalk, 3=junction, 4=lane, 5=stop_sign, 6=signal,
            7=yield, 8=overlap, 9=clear_area, 10=speed_bump, 11=pnc_junction
  Header:   1=version, 2=date, 3={1=proj4}, 4=district, 8/9/10/11=bbox e/n/e/n (f64)
  Lane:     1=id{1=str}, 2=central_curve, 5=length(f64), 6=speed_limit(f64),
            7=overlap_id, 8=predecessor_id, 9=successor_id, 10/11=fwd neighbors,
            12=type, 13=turn, 14=left_reverse_neighbor
  Id:       1=id string.  Curve: recursive leaf points {1:x f64, 2:y f64, 3:z f64}
            (standard Curve{segment{line_segment{point}}} nesting AND the vendor's
            flattened Curve{point} both occur; collect_points walks both).
Cross-validation: base_map.txt (7.4 GB text format of the same city) -- lane id
109229 coordinate chain / speed limits / predecessor ids match (P0 probe).

Coordinates: UTM zone 50N meters (proj4 in every header; Linyi ~easting 5xx km,
northing 3.87 M). No conversion needed for the map side; bag-side localization
(WGS84 or local ENU) is converted by g1_bag_to_scenario.py.

Pure stdlib (struct/varint only) -- import-safe everywhere, incl. the lab42
apollo-audit venv without protobuf installed.
"""

from __future__ import annotations

import struct
from pathlib import Path

# ---------------------------------------------------------------------------
# Minimal wire-format decoder (tolerant: unknown fields skipped, no schema needed
# to *walk*; schema constants below only name what we read).
# ---------------------------------------------------------------------------
WT_VARINT, WT_F64, WT_LEN, WT_F32 = 0, 1, 2, 5


def read_varint(buf: bytes, i: int, end: int):
    v = 0
    s = 0
    while i < end:
        x = buf[i]
        i += 1
        v |= (x & 0x7F) << s
        s += 7
        if not x & 0x80:
            return v, i
        if s > 63:
            return None, i
    return None, i


def iter_fields(buf: bytes):
    """Yield (field_number, wire_type, value) for one message; raises on malformed."""
    i, end = 0, len(buf)
    while i < end:
        tag, i = read_varint(buf, i, end)
        if tag is None or tag >> 3 == 0:
            raise ValueError("bad tag")
        fn, wt = tag >> 3, tag & 7
        if wt == WT_VARINT:
            v, i = read_varint(buf, i, end)
            if v is None:
                raise ValueError("bad varint")
        elif wt == WT_F64:
            if i + 8 > end:
                raise ValueError("bad f64")
            v = struct.unpack_from("<d", buf, i)[0]
            i += 8
        elif wt == WT_F32:
            if i + 4 > end:
                raise ValueError("bad f32")
            v = struct.unpack_from("<f", buf, i)[0]
            i += 4
        elif wt == WT_LEN:
            ln, i = read_varint(buf, i, end)
            if ln is None or i + ln > end:
                raise ValueError("bad len")
            v = buf[i:i + ln]
            i += ln
        else:
            raise ValueError(f"wire type {wt}")
        yield fn, wt, v


def parse_id(buf: bytes) -> str:
    for fn, wt, v in iter_fields(buf):
        if fn == 1 and wt == WT_LEN:
            return v.decode("utf-8", "replace")
    return ""


def _point_xyz(buf: bytes):
    """(x, y, z) when buf is a point-like message {1: x f64, 2: y f64, 3: z f64?}
    (the vendor writes 2-double points, 18 bytes; z-less), else None."""
    try:
        fields = list(iter_fields(buf))
    except ValueError:
        return None
    if not (2 <= len(fields) <= 3) or any(wt != WT_F64 for _, wt, _ in fields):
        return None
    if [fn for fn, _, _ in fields][:2] != [1, 2]:
        return None
    z = fields[2][2] if len(fields) == 3 and fields[2][0] == 3 else 0.0
    return (fields[0][2], fields[1][2], z)


def collect_points(buf: bytes, depth: int = 0):
    """Recursively collect (x, y, z) point leaves of a curve-ish message, in order.

    Handles both the standard nesting (Curve{1: seg}{2: line}{1: point}) and the
    vendor's flattened Curve{1: point}; points carry x/y with optional z."""
    pts = []
    for fn, wt, v in iter_fields(buf):
        if wt != WT_LEN or not v:
            continue
        xyz = _point_xyz(v)
        if xyz is not None:
            pts.append(xyz)
        elif depth < 4:
            try:
                pts.extend(collect_points(v, depth + 1))
            except ValueError:
                continue
    return pts


def _curve_points(buf: bytes):
    """Lane central curve -> ordered (x, y, z) chain, strict path:
    Curve{1: CurveSegment}{1: LineSegment}{1: repeated Point} (+ vendor's flattened
    Curve{1: repeated Point}). start_position (CurveSegment field 3) is a duplicate
    of the chain head and is deliberately skipped (P0: without this the arc length
    inflates by ~one lane length per segment)."""
    pts = []
    for fn, wt, v in iter_fields(buf):
        if wt != WT_LEN or not v:
            continue
        if fn == 1:
            xyz = _point_xyz(v)
            if xyz is not None:  # flattened vendor form
                pts.append(xyz)
                continue
            # v = CurveSegment: take only its line_segment (field 1) points
            for f2, w2, v2 in iter_fields(v):
                if f2 == 1 and w2 == WT_LEN:
                    xyz2 = _point_xyz(v2)
                    if xyz2 is not None:
                        pts.append(xyz2)
                        continue
                    for f3, w3, v3 in iter_fields(v2):
                        if f3 == 1 and w3 == WT_LEN:
                            xyz3 = _point_xyz(v3)
                            if xyz3 is not None:
                                pts.append(xyz3)
    return pts


def parse_lane(buf: bytes) -> dict:
    lane = {
        "id": "",
        "xy": [],
        "length": None,
        "speed_limit": None,
        "predecessors": [],
        "successors": [],
        "left_fwd": [],
        "right_fwd": [],
        "type": None,
        "turn": None,
    }
    for fn, wt, v in iter_fields(buf):
        if fn == 1:
            lane["id"] = parse_id(v)
        elif fn == 2:
            lane["xy"] = _curve_points(v)
        elif fn == 5 and wt == WT_F64:
            lane["length"] = v
        elif fn == 6 and wt == WT_F64:
            lane["speed_limit"] = v
        elif fn == 7:
            lane.setdefault("overlaps", []).append(parse_id(v))
        elif fn == 8:
            lane["predecessors"].append(parse_id(v))
        elif fn == 9:
            lane["successors"].append(parse_id(v))
        elif fn == 10:
            lane["left_fwd"].append(parse_id(v))
        elif fn == 11:
            lane["right_fwd"].append(parse_id(v))
        elif fn == 12 and wt == WT_VARINT:
            lane["type"] = v
        elif fn == 13 and wt == WT_VARINT:
            lane["turn"] = v
    return lane


def parse_polygonish(buf: bytes):
    return collect_points(buf)


def parse_header(buf: bytes) -> dict:
    h = {"version": None, "date": None, "proj4": None, "district": None, "bbox": None}
    bbox = {}
    for fn, wt, v in iter_fields(buf):
        if fn == 1:
            h["version"] = v.decode()
        elif fn == 2:
            h["date"] = v.decode()
        elif fn == 3:
            for f2, w2, v2 in iter_fields(v):
                if f2 == 1:
                    h["proj4"] = v2.decode()
        elif fn == 4:
            h["district"] = v.decode()
        elif fn in (8, 9, 10, 11) and wt == WT_F64:
            bbox[fn] = v
    if len(bbox) == 4:
        h["bbox"] = (bbox[8], bbox[9], bbox[10], bbox[11])  # min_e, min_n, max_e, max_n
    return h


def parse_block(path) -> dict:
    """One tile .bin -> {header, lanes, crosswalks, junctions, signals, overlaps,
    stop_signs, yields} (unknown tile kinds counted only)."""
    buf = Path(path).read_bytes()
    out = {
        "header": None, "lanes": [], "crosswalks": [], "junctions": [],
        "signals": [], "overlaps": [], "stop_signs": [], "yields": [],
        "other_kinds": {},
    }
    for fn, wt, v in iter_fields(buf):
        if wt != WT_LEN:
            continue
        if fn == 1:
            out["header"] = parse_header(v)
        elif fn == 2:
            out["crosswalks"].append(parse_polygonish(v))
        elif fn == 3:
            out["junctions"].append(parse_polygonish(v))
        elif fn == 4:
            out["lanes"].append(parse_lane(v))
        elif fn == 5:
            out["stop_signs"].append(v)
        elif fn == 6:
            out["signals"].append(v)
        elif fn == 7:
            out["yields"].append(v)
        elif fn == 8:
            out["overlaps"].append(v)
        else:
            out["other_kinds"][fn] = out["other_kinds"].get(fn, 0) + 1
    return out


def parse_catelog(path) -> list:
    """base_map.catelog: protobuf index; per-block entries carry the tile file name
    (field 1 str '.bin') -- lenient: collect every '<digits>.bin' string found."""
    buf = Path(path).read_bytes()
    names = []
    for fn, wt, v in iter_fields(buf):
        if wt == WT_LEN:
            try:
                s = v.decode()
                if s.endswith(".bin"):
                    names.append(s)
            except (UnicodeDecodeError, ValueError):
                pass
    return names
