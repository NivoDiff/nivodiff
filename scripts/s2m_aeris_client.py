#!/usr/bin/env python3
"""Official AERIS S2M (SAFRAN-SURFEX/ISBA-Crocus-MEPRA) REST client for NivoDiff.

Interacts strictly with the documented public AERIS / SEDOO S2M REST API
(DOI: 10.25326/37, Vernay et al., 2022, CC BY 4.0):
  - GET  /data/versions/{uuid}
  - GET  /data/request?collection={uuid}&version={version}
  - GET  /data/download/files/shapefiles
  - POST /data/download/{uuid}          (triggers async archive & emails download link)
  - GET  /data/download/{fileName}      (downloads prepared archive once emailed)

Typical workflow:
  1. Inspect available files & sizes:
       python scripts/s2m_aeris_client.py inventory
  2. Submit split download requests to receive temporary AERIS links by email:
       python scripts/s2m_aeris_client.py request --email you@example.com --preset benchmark
  3. Fetch & extract the emailed archive URL(s) into data/raw/s2m/2024.1/:
       python scripts/s2m_aeris_client.py fetch <url_or_filename> [<url2> ...]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from typing import Dict, List, Sequence, Tuple
import urllib.parse
import urllib.request
import zipfile

S2M_UUID = "865730e8-edeb-4c6b-ae58-80f95166509b"
S2M_API_BASE = "https://api.sedoo.fr/aeris-s2m-rest"
DEFAULT_VERSION = "2024.1"
# 8 winters overlapping our 2016-2025 study period (2016-2017 .. 2023-2024)
DEFAULT_YEARS: Tuple[str, ...] = ("2016", "2017", "2018", "2019", "2020", "2021", "2022", "2023")
USER_AGENT = "NivoDiff-Research/1.0 (+https://github.com/NivoDiff/nivodiff)"

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "data" / "raw" / "s2m"


def _http_get_json(url: str, timeout: int = 30) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict, timeout: int = 30) -> Tuple[int, str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/json",
            "Accept": "text/plain, application/json, */*",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace").strip()


def fetch_versions() -> List[str]:
    res = _http_get_json(f"{S2M_API_BASE}/data/versions/{S2M_UUID}")
    return [str(v) for v in res] if isinstance(res, list) else []


def fetch_inventory(version: str = DEFAULT_VERSION) -> dict:
    q = urllib.parse.urlencode({"collection": S2M_UUID, "version": version})
    return _http_get_json(f"{S2M_API_BASE}/data/request?{q}")


def build_benchmark_batches(years: Sequence[str], preset: str = "benchmark") -> List[Tuple[str, Dict[str, Dict[str, Dict[str, List[str]]]]]]:
    """Build clean, size-bounded (<2 GB each) AERIS S2M download batches."""
    yrs = [str(y) for y in years]
    if preset == "meteo":
        return [
            (
                "safran_flat_meteo_all_france",
                {
                    "alp_flat": {"meteo": {"files": yrs}},
                    "pyr_flat": {"meteo": {"files": yrs}},
                    "cor_flat": {"meteo": {"files": yrs}},
                },
            )
        ]
    if preset == "pro":
        return [
            ("crocus_mepra_alp_allslopes_pro", {"alp_allslopes": {"pro": {"files": yrs}}}),
            (
                "crocus_mepra_pyr_cor_allslopes_pro",
                {
                    "pyr_allslopes": {"pro": {"files": yrs}},
                    "cor_allslopes": {"pro": {"files": yrs}},
                },
            ),
        ]
    if preset == "corse_pilot":
        return [
            (
                "corse_pilot_pro_and_meteo",
                {
                    "cor_flat": {"meteo": {"files": yrs}},
                    "cor_allslopes": {"pro": {"files": yrs}},
                },
            )
        ]
    # Default "benchmark": SAFRAN flat meteo (1.05 GB) + Crocus/MEPRA allslopes pro (3.52 GB)
    return [
        (
            "batch1_safran_flat_meteo",
            {
                "alp_flat": {"meteo": {"files": yrs}},
                "pyr_flat": {"meteo": {"files": yrs}},
                "cor_flat": {"meteo": {"files": yrs}},
            },
        ),
        (
            "batch2_crocus_mepra_alp_allslopes",
            {"alp_allslopes": {"pro": {"files": yrs}}},
        ),
        (
            "batch3_crocus_mepra_pyr_cor_allslopes",
            {
                "pyr_allslopes": {"pro": {"files": yrs}},
                "cor_allslopes": {"pro": {"files": yrs}},
            },
        ),
    ]


def summarize_inventory(inv: dict, years: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Return size in MB per area -> variable for the selected start years."""
    yr_set = {str(y) for y in years}
    out: Dict[str, Dict[str, float]] = {}
    for area_obj in inv.get("data", []):
        area_name = area_obj.get("originName", "unknown")
        out[area_name] = {}
        variables = area_obj.get("variables", {})
        var_items = variables.items() if isinstance(variables, dict) else [
            (v.get("originName", "unknown"), v) for v in variables
        ]
        for vname, var_obj in var_items:
            files = var_obj.get("files", {}) if isinstance(var_obj, dict) else {}
            total_bytes = 0
            if isinstance(files, dict):
                for yr_key, fsize in files.items():
                    if str(yr_key) in yr_set:
                        total_bytes += int(fsize or 0)
            else:
                for f in files:
                    if str(f.get("year", "")) in yr_set:
                        total_bytes += int(f.get("size", 0) or 0)
            out[area_name][str(vname)] = round(total_bytes / (1024.0 * 1024.0), 1)
    return out


def _safe_extract_zip(zf: zipfile.ZipFile, dest: Path) -> List[Path]:
    extracted: List[Path] = []
    dest_resolved = dest.resolve()
    for member in zf.infolist():
        if member.is_dir():
            continue
        target = (dest / member.filename).resolve()
        if not str(target).startswith(str(dest_resolved) + os.sep):
            raise ValueError(f"Unsafe zip member path: {member.filename}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        extracted.append(target)
    return extracted


def _safe_extract_tar(tf: tarfile.TarFile, dest: Path) -> List[Path]:
    extracted: List[Path] = []
    dest_resolved = dest.resolve()
    for member in tf.getmembers():
        if not member.isfile():
            continue
        target = (dest / member.name).resolve()
        if not str(target).startswith(str(dest_resolved) + os.sep):
            raise ValueError(f"Unsafe tar member path: {member.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        src = tf.extractfile(member)
        if src is not None:
            with src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted


def _extract_archive_recursive(archive_path: Path, dest_dir: Path) -> List[Path]:
    """Extract zip/tar/gz archive (including nested archives) into dest_dir."""
    extracted: List[Path] = []
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            extracted = _safe_extract_zip(zf, dest_dir)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            extracted = _safe_extract_tar(tf, dest_dir)
    else:
        return [archive_path]

    # Unpack nested zip/tar archives if AERIS wrapped per-area zips inside an outer archive
    final_files: List[Path] = []
    for p in extracted:
        if p.suffix.lower() in (".zip", ".tar", ".tgz") or p.name.lower().endswith(".tar.gz"):
            sub_dir = p.parent / p.stem
            final_files.extend(_extract_archive_recursive(p, sub_dir))
        else:
            final_files.append(p)
    return final_files


def normalize_download_url(url_or_name: str) -> str:
    s = url_or_name.strip()
    if s.startswith("http://") or s.startswith("https://"):
        return s
    return f"{S2M_API_BASE}/data/download/{urllib.parse.quote(s)}"


def download_and_extract(
    url_or_name: str,
    out_dir: Path,
    *,
    keep_archive: bool = False,
    timeout: int = 120,
) -> List[Path]:
    """Stream an emailed AERIS S2M archive URL and extract all NetCDF files."""
    url = normalize_download_url(url_or_name)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parsed = urllib.parse.urlparse(url)
    fname = Path(urllib.parse.unquote(parsed.path)).name or "s2m_archive.bin"
    archive_path = out_dir / fname
    tmp_path = out_dir / f".{fname}.part"

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"Downloading {url} -> {archive_path} ...", flush=True)
    total_written = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_len = resp.headers.get("Content-Length")
        total_mb = int(content_len) / (1024 * 1024) if content_len and content_len.isdigit() else None
        last_report = 0
        with tmp_path.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                total_written += len(chunk)
                if total_written - last_report >= 50 * 1024 * 1024:
                    last_report = total_written
                    if total_mb:
                        print(f"  {total_written / (1024*1024):.1f} / {total_mb:.1f} MB", flush=True)
                    else:
                        print(f"  {total_written / (1024*1024):.1f} MB", flush=True)
    tmp_path.replace(archive_path)
    print(f"Downloaded {total_written / (1024*1024):.1f} MB.", flush=True)

    if archive_path.suffix.lower() == ".nc":
        return [archive_path]

    files = _extract_archive_recursive(archive_path, out_dir)
    if not keep_archive and archive_path.exists() and archive_path not in files:
        archive_path.unlink()
    nc_files = [p for p in files if p.suffix.lower() == ".nc"]
    print(f"Extracted {len(files)} file(s) ({len(nc_files)} NetCDF files) into {out_dir}.", flush=True)
    return files


def cmd_inventory(args: argparse.Namespace) -> int:
    versions = fetch_versions()
    print(f"AERIS S2M UUID: {S2M_UUID}")
    print(f"Available versions: {versions}")
    inv = fetch_inventory(args.version)
    years = args.years.split(",") if args.years else list(DEFAULT_YEARS)
    summary = summarize_inventory(inv, years)
    print(f"\nVersion {args.version} sizes (MB) for start years {years}:")
    for area, vars_mb in summary.items():
        parts = ", ".join(f"{k}={v:.1f} MB" for k, v in vars_mb.items())
        print(f"  {area:15s}: {parts}")
    return 0


def cmd_request(args: argparse.Namespace) -> int:
    years = args.years.split(",") if args.years else list(DEFAULT_YEARS)
    batches = build_benchmark_batches(years, preset=args.preset)
    url = f"{S2M_API_BASE}/data/download/{S2M_UUID}"
    for label, areas in batches:
        payload = {
            "areas": areas,
            "email": args.email,
            "datasetVersion": args.version,
        }
        print(f"\n[{label}] POST {url}")
        print(f"  areas={list(areas.keys())}, version={args.version}, years={years[0]}..{years[-1]}")
        if args.dry_run:
            print("  (dry-run: not submitted)")
            continue
        status, body = _http_post_json(url, payload)
        print(f"  HTTP {status}: {body}")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) / args.version
    all_files: List[Path] = []
    for item in args.urls:
        all_files.extend(download_and_extract(item, out_dir, keep_archive=args.keep_archive))
    nc_files = sorted(p for p in out_dir.rglob("*.nc"))
    print(f"\nTotal NetCDF files present under {out_dir}: {len(nc_files)}")
    for p in nc_files[:20]:
        print(f"  {p.relative_to(out_dir)} ({p.stat().st_size / (1024*1024):.1f} MB)")
    if len(nc_files) > 20:
        print(f"  ... (+{len(nc_files) - 20} more)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AERIS S2M (2024.1) REST client for NivoDiff")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_inv = sub.add_parser("inventory", help="Query AERIS S2M versions and file sizes")
    p_inv.add_argument("--version", default=DEFAULT_VERSION)
    p_inv.add_argument("--years", default=",".join(DEFAULT_YEARS))
    p_inv.set_defaults(func=cmd_inventory)

    p_req = sub.add_parser("request", help="Submit async S2M download request(s) (link sent by email)")
    p_req.add_argument("--email", required=True, help="Recipient email for AERIS download link(s)")
    p_req.add_argument("--version", default=DEFAULT_VERSION)
    p_req.add_argument("--years", default=",".join(DEFAULT_YEARS))
    p_req.add_argument("--preset", choices=("benchmark", "meteo", "pro", "corse_pilot"), default="benchmark")
    p_req.add_argument("--dry-run", action="store_true")
    p_req.set_defaults(func=cmd_request)

    p_fetch = sub.add_parser("fetch", help="Download and extract emailed AERIS S2M archive URL(s)")
    p_fetch.add_argument("urls", nargs="+", help="Full AERIS download URL(s) or archive filename(s)")
    p_fetch.add_argument("--version", default=DEFAULT_VERSION)
    p_fetch.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_fetch.add_argument("--keep-archive", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
