"""End-to-end & unit tests for automated SNOWPACK dynamic grid patch export and zero-downtime Cloud Run hot-reload."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.export_live_grid_patch import DYNAMIC_CHANNELS, export_live_grid_patch

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_france_data(tmp_path: Path, snowpack_date: str = "2026-12-27", fill_p_live: int = 80) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    massifs = [
        {
            "key": f"m{i:02d}",
            "name": f"Massif {i}",
            "mountain": "Alpes du Nord",
            "bera_code": i + 1,
            "lat": 45.2,
            "lon": 6.1,
            "r1": 2,
            "r2": 3,
            "rmax": 3,
            "alt": 2200,
            "loc1": "<2200",
            "loc2": ">2200",
            "date": snowpack_date,
            "date_validite": f"{snowpack_date}T18:00:00",
            "aspects": ["N", "NE", "NW"],
            "wind_dir": 270,
            "vw": 8.0,
            "snow72": 15.0,
            "snowline_n": 1400,
            "snowline_s": 1600,
            "accidentel": "Plaques à vent",
        }
        for i in range(36)
    ]
    regions = []
    for key, ny, nx in (("alpes", 40, 40), ("pyrenees", 35, 35), ("corse", 32, 32)):
        n = ny * nx
        arr = np.zeros((n, 12), dtype=np.uint8)
        # Static terrain channels: z, slope, aspect, massif_idx, forest, runout_alpha
        arr[:, 0] = 200  # z low byte
        arr[:, 1] = 8    # z high byte (~2248 m)
        arr[:, 2] = 35   # slope
        arr[:, 3] = 10   # aspect
        arr[:, 5] = (np.arange(n) % 36).astype(np.uint8)
        arr[:, 10] = 15  # forest
        arr[:, 11] = 28  # runout
        # Dynamic channels: sx, p_live, p_d3, s_sk, ac
        arr[:, 4] = 45
        arr[:, 6] = fill_p_live
        arr[:, 7] = min(250, fill_p_live + 10)
        arr[:, 8] = 60
        arr[:, 9] = 40
        fname = f"{key}_grid.bin"
        (data_dir / fname).write_bytes(arr.tobytes())
        regions.append({"key": key, "file": fname, "ny": ny, "nx": nx, "stride": 12, "bounds": [44.0, 46.0, 5.0, 7.0]})

    meta = {
        "stride": 12,
        "model_version": "NivoDiff v5e (test)",
        "target_date": snowpack_date,
        "snowpack_date": snowpack_date,
        "built_at_utc": f"{snowpack_date}T05:35:00Z",
        "nivose_date": f"{snowpack_date}T05:00Z",
        "nivose_stations_active": 27,
        "snowpack_elevations_m": [2100, 2500, 3000],
        "forcing_pipeline": "SAFRAN-lite",
        "bounds": [41.68, 46.42, -1.32, 9.30],
        "regions": regions,
        "massifs": massifs,
        "calib": {"n": 6931, "ece_cal": 0.0051, "brier_cal": 0.095, "bins": []},
    }
    (data_dir / "france_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return data_dir


def test_export_live_grid_patch_roundtrip_and_checksums(tmp_path: Path) -> None:
    data_dir = _make_synthetic_france_data(tmp_path, snowpack_date="2026-12-27", fill_p_live=92)
    out_dir = tmp_path / "patch"
    manifest = export_live_grid_patch(data_dir=data_dir, out_dir=out_dir)

    assert manifest["schema_version"] == 1
    assert manifest["snowpack_date"] == "2026-12-27"
    assert len(manifest["massifs"]) == 36
    assert len(manifest["regions"]) == 3

    for rm in manifest["regions"]:
        gz_bytes = (out_dir / rm["file"]).read_bytes()
        assert hashlib.sha256(gz_bytes).hexdigest() == rm["gz_sha256"]
        raw = gzip.decompress(gz_bytes)
        assert len(raw) == rm["raw_bytes"]
        assert hashlib.sha256(raw).hexdigest() == rm["raw_sha256"]
        planar = np.frombuffer(raw, dtype=np.uint8).reshape(len(DYNAMIC_CHANNELS), rm["ny"] * rm["nx"])
        assert np.all(planar[1] == 92)  # p_live channel
        assert np.all(planar[2] == 102)  # p_d3 channel


def test_node_grid_updater_apply_integrity_and_bra_preservation(tmp_path: Path) -> None:
    data_dir = _make_synthetic_france_data(tmp_path, snowpack_date="2026-12-27", fill_p_live=115)
    out_dir = tmp_path / "patch"
    export_live_grid_patch(data_dir=data_dir, out_dir=out_dir)

    js = r"""
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const { createGridUpdater, applyPlanarChannelsInPlace } = require("./webapp/grid_updater");
const { createBraManager } = require("./webapp/bra_updater");

const patchDir = process.argv[1];
const manifest = JSON.parse(fs.readFileSync(path.join(patchDir, "live_patch_manifest.json"), "utf8"));

// Build initial baseline grids on an older date (2026-12-26) with distinct static & dynamic bytes
const meta = {
  ...manifest,
  snowpack_date: "2026-12-26",
  built_at_utc: "2026-12-26T16:30:00Z",
  grid_patch_id: null,
  massifs: manifest.massifs.map((m) => ({ ...m, r1: 2, r2: 2 })),
};
const regions = manifest.regions.map((r) => {
  const sab = new SharedArrayBuffer(r.ny * r.nx * r.stride);
  const buf = Buffer.from(sab);
  for (let i = 0; i < r.ny * r.nx; i++) {
    const o = i * r.stride;
    buf[o + 0] = 123; // static z_lo
    buf[o + 1] = 7;   // static z_hi
    buf[o + 2] = 33;  // static slope
    buf[o + 3] = 19;  // static aspect
    buf[o + 4] = 40;  // old sx
    buf[o + 5] = i % 36; // static massif_idx
    buf[o + 6] = 50;  // old p_live
    buf[o + 7] = 60;  // old p_d3
    buf[o + 8] = 70;  // old s_sk
    buf[o + 9] = 80;  // old ac
    buf[o + 10] = 22; // static forest
    buf[o + 11] = 27; // static runout
  }
  return { key: r.key, ny: r.ny, nx: r.nx, stride: r.stride, buf };
});

const bra = createBraManager(meta, { firestoreEnabled: false });
// Simulate a live BRA update that MUST be preserved after grid hot-reload
bra.state.liveMassifs[0].r1 = 4;
bra.state.liveMassifs[0].snow72 = 42.5;
const verBefore = bra.state.version;

let corruptAsset = false;
let return304 = false;
let overrideDate = null;

async function mockFetch(url, reqOpts) {
  const name = path.basename(String(url).split("?")[0]);
  if (name === "live_patch_manifest.json") {
    if (return304 && reqOpts && reqOpts.headers && reqOpts.headers["If-None-Match"] === '"v1"') {
      return { status: 304, ok: false, headers: new Map() };
    }
    const body = overrideDate ? { ...manifest, snowpack_date: overrideDate, patch_id: overrideDate + "_old" } : manifest;
    return {
      status: 200,
      ok: true,
      headers: { get: (k) => (k.toLowerCase() === "etag" ? '"v1"' : null) },
      json: async () => body,
    };
  }
  let buf = fs.readFileSync(path.join(patchDir, name));
  if (corruptAsset && name === "alpes_dyn.bin.gz") {
    buf = Buffer.from(buf);
    buf[buf.length - 1] ^= 0xff;
  }
  return {
    status: 200,
    ok: true,
    arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  };
}

let applyCount = 0;
const updater = createGridUpdater({
  meta,
  regions,
  onApplyPatch: async ({ manifest: m, staged }) => {
    for (const reg of regions) {
      const item = staged.get(reg.key);
      applyPlanarChannelsInPlace(reg.buf, reg.stride, item.spec.channels, item.planarBuf);
    }
    meta.snowpack_date = m.snowpack_date;
    bra.updateBaselineMassifs(m.massifs, m.patch_id);
    applyCount++;
  },
  opts: { fetchFn: mockFetch, minForceIntervalMs: 0, autoPollMs: 0 },
});

(async () => {
  // 1) Corrupted payload must fail with ZERO mutation
  corruptAsset = true;
  const rBad = await updater.checkAndApplyUpdate({ force: true });
  assert.strictEqual(rBad.updated, false);
  assert.strictEqual(rBad.reason, "error");
  assert.strictEqual(applyCount, 0);
  assert.strictEqual(regions[0].buf[6], 50);

  // 2) Stale older snowpack_date must be refused (no downgrade)
  corruptAsset = false;
  overrideDate = "2026-12-20";
  const rStale = await updater.checkAndApplyUpdate({ force: true });
  assert.strictEqual(rStale.updated, false);
  assert.strictEqual(rStale.reason, "stale_remote_date");
  assert.strictEqual(applyCount, 0);

  // 3) Valid newer patch applies cleanly in-place, preserving static bytes & live BRA/AROME
  overrideDate = null;
  const rOk = await updater.checkAndApplyUpdate({ force: true });
  assert.strictEqual(rOk.updated, true);
  assert.strictEqual(applyCount, 1);
  assert.strictEqual(meta.snowpack_date, "2026-12-27");
  assert.notStrictEqual(bra.state.version, verBefore);
  // Dynamic bytes updated
  assert.strictEqual(regions[0].buf[4], 45);
  assert.strictEqual(regions[0].buf[6], 115);
  assert.strictEqual(regions[0].buf[7], 125);
  assert.strictEqual(regions[0].buf[8], 60);
  assert.strictEqual(regions[0].buf[9], 40);
  // Static terrain bytes completely untouched
  assert.strictEqual(regions[0].buf[0], 123);
  assert.strictEqual(regions[0].buf[1], 7);
  assert.strictEqual(regions[0].buf[2], 33);
  assert.strictEqual(regions[0].buf[3], 19);
  assert.strictEqual(regions[0].buf[5], 0);
  assert.strictEqual(regions[0].buf[10], 22);
  assert.strictEqual(regions[0].buf[11], 27);
  // Live BRA & AROME preserved
  assert.strictEqual(bra.state.liveMassifs[0].r1, 4);
  assert.strictEqual(bra.state.liveMassifs[0].snow72, 42.5);

  // 4) Re-checking same patch_id or HTTP 304 is a clean no-op
  const rDup = await updater.checkAndApplyUpdate({ force: true });
  assert.strictEqual(rDup.updated, false);
  assert.strictEqual(rDup.reason, "up_to_date");
  return304 = true;
  const r304 = await updater.checkAndApplyUpdate({ force: false });
  assert.strictEqual(r304.updated, false);
  assert.strictEqual(r304.reason, "not_modified");
  console.log("ALL_NODE_GRID_SYNC_CHECKS_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    res = subprocess.run(
        ["node", "-e", js, str(out_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Node test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "ALL_NODE_GRID_SYNC_CHECKS_OK" in res.stdout
