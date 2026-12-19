"""Stratified 1D snowpack representation and parsers (SNOWPACK .pro & synthetic profiles).

Conventions throughout NivoDiff:
- Layers are ordered **top-to-bottom** (index 0 = snow surface, index N-1 = basal layer above ground).
- All physical units are strict SI:
  * thickness h: m
  * density rho: kg m^-3
  * temperature T: K (or deg C converted to K)
  * grain_size / optical diameter d_g: m (typically 0.2e-3 to 5.0e-3 m)
  * ssa (specific surface area): m^2 kg^-1
  * lwc (volumetric liquid water content): dimensionless fraction [0, 1]
  * grain_type: simplified ICSSG integer class:
      0 = PP (Precipitation Particles / new snow)
      1 = DF (Decomposing & Fragmented)
      2 = RG (Rounded Grains / wind-packed & sintered slabs)
      3 = FC (Faceted Crystals — persistent weak layer)
      4 = DH (Depth Hoar — persistent weak layer)
      5 = SH (Surface Hoar — persistent weak layer)
      6 = MF (Melt Forms / melt-freeze crusts)
      7 = IF (Ice Formations)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

GRAIN_TYPES: Dict[int, str] = {
    0: "PP",
    1: "DF",
    2: "RG",
    3: "FC",
    4: "DH",
    5: "SH",
    6: "MF",
    7: "IF",
}
NUM_GRAIN_TYPES = len(GRAIN_TYPES)

# Map SNOWPACK 3-digit grain shape code (first digit = primary ICSSG class 1..9) to 0..7
_SNOWPACK_PRIMARY_MAP: Dict[int, int] = {
    1: 0,  # PP
    2: 1,  # DF
    3: 2,  # RG
    4: 3,  # FC
    5: 4,  # DH
    6: 5,  # SH
    7: 6,  # MF
    8: 7,  # IF
    9: 3,  # FCxr -> treat as FC-like weak/transitional
}


@dataclass
class SnowProfile:
    """Single 1D stratified snowpack profile (ordered top-to-bottom, SI units)."""

    thickness: np.ndarray  # [N] m (> 0)
    density: np.ndarray  # [N] kg m^-3
    temperature: np.ndarray  # [N] K
    grain_size: np.ndarray  # [N] m (grain diameter)
    grain_type: np.ndarray  # [N] int in [0, 7]
    lwc: np.ndarray  # [N] volumetric liquid water fraction [0, 1]
    timestamp: Optional[str] = None
    metadata: Optional[Dict[str, object]] = None

    def __post_init__(self) -> None:
        self.thickness = np.ascontiguousarray(self.thickness, dtype=np.float32)
        self.density = np.ascontiguousarray(self.density, dtype=np.float32)
        self.temperature = np.ascontiguousarray(self.temperature, dtype=np.float32)
        self.grain_size = np.ascontiguousarray(self.grain_size, dtype=np.float32)
        self.grain_type = np.ascontiguousarray(self.grain_type, dtype=np.int64)
        self.lwc = np.ascontiguousarray(self.lwc, dtype=np.float32)
        n = len(self.thickness)
        for name, arr in [
            ("density", self.density),
            ("temperature", self.temperature),
            ("grain_size", self.grain_size),
            ("grain_type", self.grain_type),
            ("lwc", self.lwc),
        ]:
            if len(arr) != n:
                raise ValueError(f"Layer array '{name}' has length {len(arr)}, expected {n}")

    @property
    def num_layers(self) -> int:
        return int(len(self.thickness))

    @property
    def total_depth(self) -> float:
        return float(np.sum(self.thickness))


@dataclass
class SnowProfileBatch:
    """Padded PyTorch batch of 1D snowpack profiles (ordered top-to-bottom)."""

    thickness: torch.Tensor  # [B, N_max] m
    density: torch.Tensor  # [B, N_max] kg m^-3
    temperature: torch.Tensor  # [B, N_max] K
    grain_size: torch.Tensor  # [B, N_max] m
    grain_type: torch.Tensor  # [B, N_max] long in [0, 7]
    lwc: torch.Tensor  # [B, N_max] fraction
    mask: torch.Tensor  # [B, N_max] bool (True for valid layers)

    def to(self, device: torch.device | str) -> "SnowProfileBatch":
        return SnowProfileBatch(
            thickness=self.thickness.to(device),
            density=self.density.to(device),
            temperature=self.temperature.to(device),
            grain_size=self.grain_size.to(device),
            grain_type=self.grain_type.to(device),
            lwc=self.lwc.to(device),
            mask=self.mask.to(device),
        )


def collate_profiles(profiles: Sequence[SnowProfile]) -> SnowProfileBatch:
    """Pad variable-length SnowProfile instances into a contiguous PyTorch batch."""
    if not profiles:
        raise ValueError("Cannot collate an empty list of profiles")
    bsz = len(profiles)
    n_max = max(p.num_layers for p in profiles)

    thickness = torch.zeros((bsz, n_max), dtype=torch.float32)
    density = torch.full((bsz, n_max), 200.0, dtype=torch.float32)
    temperature = torch.full((bsz, n_max), 268.15, dtype=torch.float32)
    grain_size = torch.full((bsz, n_max), 1.0e-3, dtype=torch.float32)
    grain_type = torch.zeros((bsz, n_max), dtype=torch.long)
    lwc = torch.zeros((bsz, n_max), dtype=torch.float32)
    mask = torch.zeros((bsz, n_max), dtype=torch.bool)

    for b, p in enumerate(profiles):
        n = p.num_layers
        thickness[b, :n] = torch.from_numpy(p.thickness.copy())
        density[b, :n] = torch.from_numpy(p.density.copy())
        temperature[b, :n] = torch.from_numpy(p.temperature.copy())
        grain_size[b, :n] = torch.from_numpy(p.grain_size.copy())
        grain_type[b, :n] = torch.from_numpy(p.grain_type.copy())
        lwc[b, :n] = torch.from_numpy(p.lwc.copy())
        mask[b, :n] = True

    return SnowProfileBatch(
        thickness=thickness,
        density=density,
        temperature=temperature,
        grain_size=grain_size,
        grain_type=grain_type,
        lwc=lwc,
        mask=mask,
    )


def parse_snowpack_pro(path: Path) -> List[SnowProfile]:
    """Parse an SLF SNOWPACK `.pro` file into top-to-bottom SnowProfile objects.

    SNOWPACK `.pro` files store layers bottom-to-top using numeric section codes:
      0500 = timestamp
      0501 = height of layer tops above ground (cm)
      0502 = element density (kg m^-3)
      0503 = element temperature (deg C)
      0506 = liquid water content (% vol)
      0512 = grain size (mm)
      0513 = grain type (3-digit Swiss code)
    """
    profiles: List[SnowProfile] = []
    in_data = False
    cur: Dict[str, List[float]] = {}
    cur_ts: Optional[str] = None

    def _flush() -> None:
        if cur_ts is None or "0501" not in cur or "0502" not in cur:
            return
        heights_cm = np.asarray(cur["0501"], dtype=np.float32)
        dens = np.asarray(cur["0502"], dtype=np.float32)
        n_elem = len(dens)
        if n_elem == 0:
            return

        # SNOWPACK 0501 lists either node heights (length n_elem + 1, starting at 0.0)
        # or element heights (length n_elem; > 0 snow top height cm, < 0 soil bottom height cm).
        if len(heights_cm) == n_elem + 1:
            valid = heights_cm[1:] > 0.0
            if not np.any(valid):
                return
            h_m = np.diff(heights_cm)[valid] * 1e-2
        elif len(heights_cm) >= n_elem:
            elem_heights = heights_cm[:n_elem]
            valid = elem_heights > 0.0
            if not np.any(valid):
                return
            snow_tops_cm = elem_heights[valid]
            h_m = np.diff(np.concatenate([[0.0], snow_tops_cm])) * 1e-2
        else:
            return

        dens = dens[valid]
        if len(h_m) == 0:
            return
        dens = np.where(dens <= 0.0, 200.0, dens)

        def _extract_elem(code: str, default: float) -> np.ndarray:
            raw = cur.get(code)
            if raw is None or len(raw) == 0:
                return np.full(int(np.sum(valid)), default, dtype=np.float32)
            arr = np.asarray(raw, dtype=np.float32)
            # Real SNOWPACK 3.7.0 writes n_elem + 1 values for 0513 (trailing surface code)
            if len(arr) >= n_elem:
                arr = arr[:n_elem]
            else:
                pad = np.full(n_elem - len(arr), default, dtype=np.float32)
                arr = np.concatenate([arr, pad])
            return arr[valid]

        temp_c = _extract_elem("0503", -5.0)
        temp_c = np.where(temp_c < -150.0, -5.0, temp_c)

        lwc_pct = _extract_elem("0506", 0.0)
        lwc_pct = np.where(lwc_pct < 0.0, 0.0, lwc_pct)

        gsize_mm = _extract_elem("0512", 1.0)
        gsize_mm = np.where(gsize_mm <= 0.0, 1.0, gsize_mm)

        gtype_raw = _extract_elem("0513", 330.0)

        gtype = np.array(
            [_SNOWPACK_PRIMARY_MAP.get(int(abs(c)) // 100, 2) for c in gtype_raw],
            dtype=np.int64,
        )

        # Reverse from bottom-to-top -> top-to-bottom
        profiles.append(
            SnowProfile(
                thickness=np.clip(h_m[::-1], 1e-3, None),
                density=np.clip(dens[::-1], 30.0, 917.0),
                temperature=temp_c[::-1] + 273.15,
                grain_size=np.clip(gsize_mm[::-1] * 1e-3, 1e-4, 2e-2),
                grain_type=gtype[::-1],
                lwc=np.clip(lwc_pct[::-1] * 1e-2, 0.0, 1.0),
                timestamp=cur_ts,
            )
        )

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line == "[DATA]":
                in_data = True
                continue
            if not in_data:
                continue
            parts = [p.strip() for p in line.split(",")]
            code = parts[0]
            if code == "0500":
                _flush()
                cur = {}
                cur_ts = parts[1] if len(parts) > 1 else None
            elif code in ("0501", "0502", "0503", "0506", "0512", "0513") and len(parts) >= 3:
                try:
                    # parts[1] is element count in SNOWPACK .pro format
                    cur[code] = [float(x) for x in parts[2:]]
                except ValueError:
                    continue
        _flush()
    return profiles


def parse_latest_snowpack_profile(
    pro_path: str | Path,
    max_date: Optional[str] = None,
) -> Optional[SnowProfile]:
    """Return the latest snow-covered profile in ``pro_path``, or ``None`` if melted out to bare ground.

    Unlike ``parse_snowpack_pro(pro_path)[-1]``, this checks the last ``0500`` timestamp
    (optionally ``<= max_date`` in ``YYYY-MM-DD`` format) so a bare-ground tail ``0501,1,0``
    returns ``None`` instead of a stale pre-melt profile from weeks earlier.
    """
    path = Path(pro_path)
    if not path.exists():
        return None
    profs = parse_snowpack_pro(path)
    if not profs:
        return None

    def _iso_ymd(ts: Optional[str]) -> str:
        s = (ts or "").strip()
        if len(s) >= 10 and s[2] == "." and s[5] == ".":
            return f"{s[6:10]}-{s[3:5]}-{s[0:2]}"
        return s[:10]

    last_0500_ymd = ""
    in_data = False
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if line == "[DATA]":
                in_data = True
                continue
            if in_data and line.startswith("0500,"):
                ts = line.split(",", 2)[1].strip()
                ymd = _iso_ymd(ts)
                if max_date is None or ymd <= max_date:
                    last_0500_ymd = ymd

    if max_date is not None:
        profs = [p for p in profs if _iso_ymd(p.timestamp) <= max_date]
        if not profs:
            return None

    latest_prof = profs[-1]
    if last_0500_ymd and _iso_ymd(latest_prof.timestamp) < last_0500_ymd:
        # Snowpack melted completely to bare ground after latest_prof.timestamp
        return None
    return latest_prof


def make_archetype_profile(archetype: str) -> SnowProfile:
    """Create canonical Alpine dry-snow profiles for physical verification & intuition.

    Archetypes:
      - 'persistent_slab': cohesive wind-packed RG slab (0.45 m) over buried SH/FC weak layer (0.04 m)
      - 'deep_bridged_slab': thick stiff slab (1.10 m, 340 kg/m^3) bridging deep DH (tricky Danger 1-2 thin-spot trap!)
      - 'soft_loose_over_facets': low-cohesion PP/DF (0.35 m, 95 kg/m^3) over FC (easy initiation, poor propagation)
      - 'well_bonded_spring_dry': dense well-sintered RG/MF base, no persistent weak layer (stable!)
    """
    if archetype == "persistent_slab":
        return SnowProfile(
            thickness=np.array([0.15, 0.30, 0.04, 0.60]),
            density=np.array([180.0, 275.0, 130.0, 320.0]),
            temperature=np.array([266.0, 267.5, 269.0, 271.0]),
            grain_size=np.array([0.4e-3, 0.5e-3, 3.0e-3, 1.0e-3]),
            grain_type=np.array([1, 2, 5, 2]),  # DF, RG slab, SH weak layer, RG base
            lwc=np.zeros(4),
            metadata={"archetype": archetype},
        )
    if archetype == "deep_bridged_slab":
        return SnowProfile(
            thickness=np.array([0.20, 0.35, 0.30, 0.06, 0.40]),
            density=np.array([250.0, 320.0, 340.0, 260.0, 380.0]),
            temperature=np.array([265.0, 267.0, 269.0, 270.5, 272.0]),
            grain_size=np.array([0.5e-3, 0.6e-3, 0.8e-3, 3.5e-3, 1.2e-3]),
            grain_type=np.array([2, 2, 2, 4, 2]),  # Stiff 0.85 m RG slab bridging densified basal DH
            lwc=np.zeros(5),
            metadata={"archetype": archetype},
        )
    if archetype == "soft_loose_over_facets":
        return SnowProfile(
            thickness=np.array([0.20, 0.15, 0.05, 0.70]),
            density=np.array([80.0, 105.0, 165.0, 310.0]),
            temperature=np.array([264.0, 266.0, 268.0, 270.5]),
            grain_size=np.array([0.8e-3, 0.7e-3, 2.5e-3, 1.0e-3]),
            grain_type=np.array([0, 1, 3, 2]),  # Soft PP/DF over FC
            lwc=np.zeros(4),
            metadata={"archetype": archetype},
        )
    if archetype == "well_bonded_spring_dry":
        return SnowProfile(
            thickness=np.array([0.15, 0.35, 0.50, 0.60]),
            density=np.array([280.0, 340.0, 390.0, 430.0]),
            temperature=np.array([269.0, 270.0, 271.0, 272.0]),
            grain_size=np.array([0.6e-3, 0.8e-3, 1.0e-3, 1.2e-3]),
            grain_type=np.array([2, 2, 6, 6]),  # Well-bonded RG / MF
            lwc=np.zeros(4),
            metadata={"archetype": archetype},
        )
    raise ValueError(f"Unknown archetype: {archetype}")
