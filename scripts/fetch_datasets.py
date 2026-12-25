"""Fetch the real datasets and rebuild the committed slices.

Usage:
  python3 scripts/fetch_datasets.py --out data/full

Public sources (no login needed):
- Kaggle Telco Customer Churn (IBM sample): blastchar/telco-customer-churn
- Kaggle Hotel Booking Demand: jessemostipak/hotel-booking-demand
- Kaggle Chest X-Ray Images (Pneumonia), Paul Mooney: range-fetches 24 real
  test-split JPEGs and writes header features only (no image bytes committed).
- NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set, NASA Ames PCoE,
  Saxena & Goebel 2008: train_FD001.txt from the public mirror
  hankroark/Turbofan-Engine-Degradation on GitHub.

Committed slices are real rows from the named files. Nothing is simulated.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import struct
import urllib.request
import zipfile
import zlib
from collections import defaultdict

TELCO_URL = "https://www.kaggle.com/api/v1/datasets/download/blastchar/telco-customer-churn"
HOTEL_URL = "https://www.kaggle.com/api/v1/datasets/download/jessemostipak/hotel-booking-demand"
CXR_URL = "https://www.kaggle.com/api/v1/datasets/download/paultimothymooney/chest-xray-pneumonia"
CMAPSS_URL = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/train_FD001.txt"
UA = {"User-Agent": "curl/8"}


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


def fetch_telco_hotel(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    counts = {}
    for name, url, inner in [
        ("telco", TELCO_URL, "WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        ("hotel", HOTEL_URL, "hotel_bookings.csv"),
    ]:
        blob = download(url)
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            data = zf.read(inner)
        path = os.path.join(out_dir, inner)
        with open(path, "wb") as handle:
            handle.write(data)
        with open(path, newline="", encoding="utf-8") as handle:
            counts[name] = sum(1 for _ in csv.DictReader(handle))
    return counts


def jpeg_header(data: bytes) -> dict:
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg_len = struct.unpack(">H", data[i + 2 : i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            precision, height, width, components = struct.unpack(">BHHB", data[i + 4 : i + 10])
            return {"precision": precision, "height": height, "width": width, "components": components}
        i += 2 + seg_len
    raise ValueError("no SOF marker")


def fetch_cxr_slice(out_csv: str, per_class: int = 12) -> int:
    def get_range(start: int, end: int) -> bytes:
        req = urllib.request.Request(CXR_URL, headers={**UA, "Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()

    req = urllib.request.Request(CXR_URL, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        size = int(resp.headers["Content-Range"].split("/")[1])
    tail = get_range(size - 70000, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i : i + 22])
    cd = get_range(cd_off, cd_off + cd_size - 1)
    entries = []
    p = 0
    while p + 46 <= len(cd) and cd[p : p + 4] == b"PK\x01\x02":
        fields = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p : p + 46])
        csz, usz, nlen, elen, clen, off = fields[8], fields[9], fields[10], fields[11], fields[12], fields[16]
        name = cd[p + 46 : p + 46 + nlen].decode("utf-8", "replace")
        if csz == 0xFFFFFFFF or usz == 0xFFFFFFFF or off == 0xFFFFFFFF:
            extra = cd[p + 46 + nlen : p + 46 + nlen + elen]
            q = 0
            while q + 4 <= len(extra):
                hid, hsz = struct.unpack("<HH", extra[q : q + 4])
                if hid == 0x0001:
                    vals = extra[q + 4 : q + 4 + hsz]
                    vp = 0
                    if usz == 0xFFFFFFFF:
                        usz = struct.unpack("<Q", vals[vp : vp + 8])[0]
                        vp += 8
                    if csz == 0xFFFFFFFF:
                        csz = struct.unpack("<Q", vals[vp : vp + 8])[0]
                        vp += 8
                    if off == 0xFFFFFFFF:
                        off = struct.unpack("<Q", vals[vp : vp + 8])[0]
                        vp += 8
                    break
                q += 4 + hsz
        entries.append({"name": name, "comp": fields[4], "csz": csz, "off": off})
        p += 46 + nlen + elen + clen

    def member(e: dict) -> bytes:
        hdr = get_range(e["off"], e["off"] + 1029)
        nlen, elen = struct.unpack("<HH", hdr[26:30])
        start = e["off"] + 30 + nlen + elen
        raw = get_range(start, start + e["csz"] - 1)
        return zlib.decompress(raw, -15) if e["comp"] == 8 else raw

    imgs = [e for e in entries if e["name"].lower().endswith(".jpeg") and "/test/" in e["name"] and "__MACOSX" not in e["name"]]
    chosen = []
    for cls in ("NORMAL", "PNEUMONIA"):
        picked = sorted([e for e in imgs if f"/{cls}/" in e["name"]], key=lambda x: x["name"])[:per_class]
        chosen.extend(picked)
    rows = []
    for e in chosen:
        data = member(e)
        info = jpeg_header(data)
        rows.append(
            {
                "file_name": e["name"].split("/")[-1],
                "split_label": "PNEUMONIA" if "/PNEUMONIA/" in e["name"] else "NORMAL",
                "width": info["width"],
                "height": info["height"],
                "components": info["components"],
                "precision": info["precision"],
                "file_bytes": len(data),
                "bytes_per_pixel": round(len(data) / (info["width"] * info["height"]), 5),
            }
        )
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def fetch_cmapss_slice(out_csv: str, rows_keep: int = 600) -> int:
    raw = download(CMAPSS_URL).decode("utf-8")
    rows = [line.split() for line in raw.splitlines() if line.strip()]
    cols = ["unit", "cycle"] + [f"op{i}" for i in (1, 2, 3)] + [f"s{i}" for i in range(1, 22)]
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(cols)
        for r in rows[:rows_keep]:
            writer.writerow([int(float(x)) if i < 2 else x for i, x in enumerate(r)])
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/full", help="where to put full Telco and Hotel CSVs")
    parser.add_argument("--skip-cxr", action="store_true")
    parser.add_argument("--skip-cmapss", action="store_true")
    args = parser.parse_args()
    print("row counts (full files):", fetch_telco_hotel(args.out))
    if not args.skip_cxr:
        print("cxr image feature rows written:", fetch_cxr_slice("data/cxr_slice_features.csv"))
    if not args.skip_cmapss:
        print("cmapss full train_FD001 rows read:", fetch_cmapss_slice("data/cmapss_slice.csv"))


if __name__ == "__main__":
    main()
