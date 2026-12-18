"""Generate live daily skier briefings for all 6 French massifs (Alps & Pyrenees)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from nivodiff.data.massifs import STUDY_MASSIFS
from nivodiff.live.forecaster import generate_live_massif_briefing

ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = ROOT / "data" / "processed" / "nivodiff_9y_calibrated.pt"
LIVE_WORK = ROOT / "data" / "processed" / "live_snowpack"
OUT_JSON = ROOT / "data" / "processed" / "live_daily_briefing.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live daily NivoDiff + SNOWPACK 3.7.0 skier briefing.")
    parser.add_argument("--date", default=dt.date.today().isoformat(), help="Target date YYYY-MM-DD (default: today)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    target_date = dt.date.fromisoformat(args.date)
    t0 = time.perf_counter()
    print(f"Generating live skier briefing for {target_date.isoformat()} across {len(STUDY_MASSIFS)} massifs...", flush=True)

    briefings = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                generate_live_massif_briefing,
                key,
                target_date,
                CKPT_PATH,
                LIVE_WORK,
            ): key
            for key in STUDY_MASSIFS
        }
        for fut in as_completed(futs):
            key = futs[fut]
            res = fut.result()
            briefings[key] = res
            b = res.get("bera") or {}
            e25 = res["elevations"].get("2500", {})
            n_rows = len(e25.get("grid", []))
            m72 = e25.get("meteo_72h", {})
            hs_n = e25.get("stratigraphy", {}).get("N", {}).get("total_depth_cm", 0)
            print(
                f"  {res['name']:<14}: BERA={b.get('risque_maxi', '?')} | 2500m N HS={hs_n}cm | "
                f"snow72={m72.get('snow72_mm', 0)}mm vw72={m72.get('vw72_mean', 0)}m/s | grid={n_rows} pts",
                flush=True,
            )

    payload = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "target_date": target_date.isoformat(),
        "massifs": {k: briefings[k] for k in STUDY_MASSIFS},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Saved live briefing ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t0:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
