#!/usr/bin/env python3
"""Print user problem reports stored in Firestore (nivodiff-db / bug_reports)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.error
import urllib.request
from typing import Any, Dict, List


def _detect_project() -> str:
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


def _get_token() -> str:
    return subprocess.check_output(
        ["gcloud", "auth", "print-access-token", "--quiet"],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


def _str(fields: Dict[str, Any], key: str) -> str:
    val = fields.get(key)
    return str(val.get("stringValue", "")) if isinstance(val, dict) else ""


def fetch_reports(project: str, database: str = "nivodiff-db", limit: int = 50) -> List[Dict[str, Any]]:
    token = _get_token()
    url = (
        f"https://firestore.googleapis.com/v1/projects/{project}/databases/{database}"
        f"/documents/bug_reports?pageSize={limit}"
    )
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "X-Goog-User-Project": project},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Firestore HTTP {exc.code}: {body[:300]}")

    rows = []
    for doc in data.get("documents", []):
        f = doc.get("fields") or {}
        ctx_raw = _str(f, "contextJson")
        try:
            ctx = json.loads(ctx_raw) if ctx_raw else {}
        except Exception:
            ctx = {}
        rows.append(
            {
                "id": _str(f, "id") or doc.get("name", "").rsplit("/", 1)[-1],
                "createdAtIso": _str(f, "createdAtIso"),
                "category": _str(f, "category"),
                "message": _str(f, "message"),
                "contact": _str(f, "contact"),
                "emailed": bool((f.get("emailed") or {}).get("booleanValue", False)),
                "context": ctx,
            }
        )
    rows.sort(key=lambda r: r["createdAtIso"], reverse=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Show NivoDiff user problem reports from Firestore.")
    ap.add_argument("--project", default=_detect_project())
    ap.add_argument("--database", default="nivodiff-db")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = fetch_reports(args.project, args.database, args.limit)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if not rows:
        print("Aucun signalement enregistré.")
        return
    for r in rows:
        ts = r["createdAtIso"][:16].replace("T", " ")
        massif = r["context"].get("massif") or "-"
        mail_flag = "mail:ok" if r["emailed"] else "firestore"
        print(f"[{ts} UTC] ({r['category']}) {massif} | {mail_flag} | contact: {r['contact'] or '-'}")
        print(f"  {r['message']}\n")


if __name__ == "__main__":
    main()
