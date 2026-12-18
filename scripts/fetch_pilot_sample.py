"""Fetch a small live pilot sample from Camptocamp (Belledonne, Aravis, Mont-Blanc)
and official Météo-France BERA XML example to verify end-to-end French data ingestion.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import requests

from nivodiff.data.bera import parse_bera_xml, records_to_dataframe
from nivodiff.data.camptocamp import (
    CamptocampClient,
    outings_to_dataframe,
    save_parquet,
    xreports_to_dataframe,
)
from nivodiff.data.massifs import PILOT_MASSIFS

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "pilot_sample"
SAMPLE_BERA_ZIP = (
    "https://static.data.gouv.fr/resources/archive-des-bulletins-avalanches/"
    "20260805-132837/donnees-expertisees-exemple-test-api-bulletin-avalanche-belledonne-20231026.zip"
)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    client = CamptocampClient(sleep_s=0.15)

    print("=== 1. Fetching live Camptocamp ski-touring outings & SERAC reports (2024-2025 winter) ===")
    all_outings = []
    all_xreports = []
    for key, m in PILOT_MASSIFS.items():
        outings = client.fetch_outings(
            area_id=m.c2c_area_id,
            date_min="2024-12-01",
            date_max="2025-04-30",
            max_docs=60,
            page_size=60,
        )
        df_o = outings_to_dataframe(outings, massif_key=key)
        all_outings.append(df_o)

        xreps = client.fetch_xreports(area_id=m.c2c_area_id, max_docs=100, page_size=100)
        df_x = xreports_to_dataframe(xreps, massif_key=key)
        all_xreports.append(df_x)

        n_avy_x = int(df_x["is_avalanche"].sum()) if not df_x.empty else 0
        print(f"  {m.name:<12}: {len(df_o):3d} outings fetched | {len(df_x):3d} SERAC reports ({n_avy_x} avalanche)")

    import pandas as pd

    df_outings = pd.concat(all_outings, ignore_index=True)
    df_xreports = pd.concat(all_xreports, ignore_index=True)
    save_parquet(df_outings, DATA_DIR / "c2c_outings_sample.parquet")
    save_parquet(df_xreports, DATA_DIR / "c2c_xreports_sample.parquet")

    print("\n=== 2. Parsing official Météo-France BERA XML sample (Belledonne) ===")
    resp = requests.get(SAMPLE_BERA_ZIP, timeout=20)
    resp.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    xml_names = [n for n in zf.namelist() if n.endswith(".xml")]
    records = [parse_bera_xml(zf.read(n)) for n in xml_names]
    df_bera = records_to_dataframe(records)
    save_parquet(df_bera, DATA_DIR / "bera_sample.parquet")
    for r in records:
        d_high, crit_ne = r.danger_at(2400, "NE")
        d_low, crit_s = r.danger_at(1800, "S")
        print(
            f"  {r.massif_name} ({r.date_bulletin}): max={r.risque_maxi}, "
            f"2400m NE -> danger={d_high} (crit={crit_ne}), 1800m S -> danger={d_low} (crit={crit_s}), "
            f"SAT1={r.sat_1}"
        )

    print(f"\nSaved pilot sample parquets under {DATA_DIR}")


if __name__ == "__main__":
    main()
