#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Downloads the three iOS 27.2.1 (24B156, iPhone14,7) IPSW members used by fwprep
via HTTP Range requests (same members and CRCs as FirmwareDownload.java).
"""
from __future__ import annotations
import argparse
import os
import struct
import sys
import time
import urllib.request
import zlib

URL_IPSW = (
    "https://updates.cdn-apple.com/2026FallFCS/c88fcdd7-5c0b-4f57-81f3-42fc081327fc/"
    "iPhone14,7_27.2.1_24B156_Restore.ipsw"
)
IPSW_SIZE = 11435790353
MEMBERS = {
    "Firmware/all_flash/DeviceTree.d27ap.im4p": 51588,
    "141-09773-235.dmg.aea": 2415919104,
    "141-10327-223.dmg.aea": 8388608000,
}


def http_range(url: str, start: int, end: int | None = None, etag: str | None = None):
    hdrs = {"Accept-Encoding": "identity"}
    if start < 0:
        hdrs["Range"] = f"bytes={start}"
    else:
        hdrs["Range"] = f"bytes={start}-{end}"
    if etag:
        hdrs["If-Range"] = etag
    req = urllib.request.Request(url, headers=hdrs)
    resp = urllib.request.urlopen(req, timeout=60)
    if resp.status != 206:
        raise RuntimeError(f"Expected HTTP 206, got {resp.status}")
    return resp


def read_range(url: str, start: int, length: int, etag: str | None = None) -> tuple[bytes, str | None]:
    end = None if start < 0 else start + length - 1
    with http_range(url, start, end, etag) as r:
        return r.read(), r.headers.get("ETag")


def parse_zip_plan(url: str):
    tail, etag = read_range(url, -65536, 65536)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("Not a zip archive")
    cd_size, cd_off = struct.unpack_from("<II", tail, eocd + 12)
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        loc = eocd - 20
        if loc < 0 or tail[loc : loc + 4] != b"PK\x06\x07":
            raise RuntimeError("Missing ZIP64 locator")
        z64_off = struct.unpack_from("<Q", tail, loc + 8)[0]
        rec, _ = read_range(url, z64_off, 56, etag)
        if rec[:4] != b"PK\x06\x06":
            raise RuntimeError("Bad ZIP64 end record")
        cd_size, cd_off = struct.unpack_from("<QQ", rec, 40)

    cd, _ = read_range(url, cd_off, cd_size, etag)
    plan = []
    p = 0
    while p + 46 <= len(cd) and cd[p : p + 4] == b"PK\x01\x02":
        method = struct.unpack_from("<H", cd, p + 10)[0]
        crc, csize, usize = struct.unpack_from("<III", cd, p + 16)
        nlen, elen, clen = struct.unpack_from("<HHH", cd, p + 28)
        hdr_off = struct.unpack_from("<I", cd, p + 42)[0]
        name = cd[p + 46 : p + 46 + nlen].decode("utf-8")
        e = p + 46 + nlen
        e_end = e + elen
        while e + 4 <= e_end:
            eid, esz = struct.unpack_from("<HH", cd, e)
            if eid == 1:
                f = e + 4
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack_from("<Q", cd, f)[0]
                    f += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack_from("<Q", cd, f)[0]
                    f += 8
                if hdr_off == 0xFFFFFFFF:
                    hdr_off = struct.unpack_from("<Q", cd, f)[0]
            e += 4 + esz
        if name in MEMBERS:
            if csize != MEMBERS[name]:
                raise RuntimeError(f"Unexpected size for {name}: {csize}")
            plan.append({
                "name": name,
                "out": os.path.basename(name),
                "method": method,
                "crc": crc,
                "csize": csize,
                "usize": usize,
                "hdr_off": hdr_off,
            })
        p += 46 + nlen + elen + clen

    plan.sort(key=lambda m: m["csize"])
    for m in plan:
        lh, _ = read_range(url, m["hdr_off"], 30, etag)
        if lh[:4] != b"PK\x03\x04":
            raise RuntimeError(f"Bad local header for {m['name']}")
        lnlen, lelen = struct.unpack_from("<HH", lh, 26)
        m["data_off"] = m["hdr_off"] + 30 + lnlen + lelen
    return plan, etag


def fetch_member(url: str, m: dict, out_dir: str, etag: str | None, skip_crc: bool = False):
    whole = os.path.join(out_dir, m["out"])
    part = whole + ".part"
    if os.path.exists(whole):
        print(f"already have {m['out']} ({os.path.getsize(whole)} bytes)", flush=True)
        return
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > m["csize"]:
        os.remove(part)
        have = 0
    while have < m["csize"]:
        try:
            t0 = time.time()
            last_log = t0
            start_have = have
            with http_range(url, m["data_off"] + have, m["data_off"] + m["csize"] - 1, etag) as r:
                with open(part, "ab") as f:
                    while have < m["csize"]:
                        chunk = r.read(min(4 << 20, m["csize"] - have))
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        now = time.time()
                        if now - last_log >= 5.0:
                            mb_s = (have - start_have) / max(0.01, now - t0) / (1 << 20)
                            pct = 100.0 * have / m["csize"]
                            print(f"{m['out']}: {pct:.1f}% ({have >> 20}/{m['csize'] >> 20} MiB) @ {mb_s:.1f} MiB/s", flush=True)
                            last_log = now
        except Exception as e:
            print(f"{m['out']}: retry after error: {e}", flush=True)
            time.sleep(2)

    if m["method"] == 8:
        raw = open(part, "rb").read()
        data = zlib.decompress(raw, -15)
        if (zlib.crc32(data) & 0xFFFFFFFF) != m["crc"]:
            os.remove(part)
            raise RuntimeError(f"CRC mismatch for {m['out']}")
        with open(part, "wb") as f:
            f.write(data)
    elif not skip_crc:
        crc = 0
        with open(part, "rb") as f:
            while True:
                buf = f.read(8 << 20)
                if not buf:
                    break
                crc = zlib.crc32(buf, crc)
        if (crc & 0xFFFFFFFF) != m["crc"]:
            os.remove(part)
            raise RuntimeError(f"CRC mismatch for {m['out']}")
    os.replace(part, whole)
    print(f"done {m['out']} ({os.path.getsize(whole)} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--only", nargs="*", help="Only fetch these basenames")
    ap.add_argument("--skip-crc", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plan, etag = parse_zip_plan(URL_IPSW)
    for m in plan:
        if args.only and m["out"] not in args.only:
            continue
        fetch_member(URL_IPSW, m, args.out_dir, etag, args.skip_crc)


if __name__ == "__main__":
    main()
