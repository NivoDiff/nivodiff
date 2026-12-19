#!/usr/bin/env python3
"""Print NivoDiff daily anonymous traffic stats stored in Firestore (nivodiff-db)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List


def _detect_default_project() -> str:
    env_p = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("CLOUDSDK_CORE_PROJECT") or ""
    if env_p.strip():
        return env_p.strip()
    try:
        out = subprocess.check_output(
            ["gcloud", "config", "get-value", "project", "--quiet"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
        return "" if out == "(unset)" else out
    except Exception:
        return ""


DEFAULT_PROJECT = _detect_default_project()
DEFAULT_DATABASE = "nivodiff-db"
DEFAULT_COLLECTION = "daily_stats"


def _get_token() -> str:
    out = subprocess.check_output(
        ["gcloud", "auth", "print-access-token", "--quiet"],
        text=True,
        stderr=subprocess.PIPE,
    )
    return out.strip()


def _parse_int(fields: Dict[str, Any], key: str) -> int:
    val = fields.get(key)
    if not isinstance(val, dict):
        return 0
    return int(val.get("integerValue", 0))


def _parse_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    fields = doc.get("fields") or {}
    name = doc.get("name", "")
    day = (fields.get("date") or {}).get("stringValue") or name.rsplit("/", 1)[-1]
    hashes = ((fields.get("visitorHashes") or {}).get("arrayValue") or {}).get("values") or []
    refs = {}
    for k, v in fields.items():
        if k.startswith("ref_") and isinstance(v, dict):
            refs[k[4:].replace("_", ".")] = int(v.get("integerValue", 0))
    return {
        "date": day,
        "uniques": len(hashes),
        "opens": _parse_int(fields, "opens"),
        "pageViews": _parse_int(fields, "pageViews"),
        "inspects": _parse_int(fields, "inspects"),
        "routes": _parse_int(fields, "routes"),
        "mobile": _parse_int(fields, "mobile"),
        "desktop": _parse_int(fields, "desktop"),
        "refs": sorted(refs.items(), key=lambda kv: (-kv[1], kv[0])),
    }


def fetch_stats(project: str, database: str, collection: str, days: int) -> List[Dict[str, Any]]:
    token = _get_token()
    url = (
        f"https://firestore.googleapis.com/v1/projects/{project}/databases/{database}"
        f"/documents/{collection}?pageSize=100"
    )
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "X-Goog-User-Project": project,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Firestore HTTP {exc.code}: {body[:300]}")
    rows = [_parse_doc(d) for d in data.get("documents", [])]
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows[:days]


def main() -> None:
    ap = argparse.ArgumentParser(description="Show NivoDiff daily traffic stats from Firestore.")
    ap.add_argument("--days", type=int, default=14, help="Number of most recent days to show (default: 14).")
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--database", default=DEFAULT_DATABASE)
    ap.add_argument("--json", action="store_true", help="Output raw JSON.")
    args = ap.parse_args()

    rows = fetch_stats(args.project, args.database, DEFAULT_COLLECTION, args.days)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if not rows:
        print("Aucune statistique enregistrée pour le moment.")
        return

    print(f"{'Date':10s} {'Uniq':>5s} {'Opens':>6s} {'Clics':>6s} {'GPX':>5s} {'Mob/Desk':>9s}  Sources")
    print("-" * 76)
    for r in rows:
        ref_str = ", ".join(f"{h}:{c}" for h, c in r["refs"][:3]) or "-"
        md = f"{r['mobile']}/{r['desktop']}"
        print(
            f"{r['date']:10s} {r['uniques']:5d} {r['opens']:6d} {r['inspects']:6d} "
            f"{r['routes']:5d} {md:>9s}  {ref_str}"
        )


if __name__ == "__main__":
    main()
