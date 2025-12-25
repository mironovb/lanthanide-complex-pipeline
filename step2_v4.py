#!/usr/bin/env python3
"""
build_eu_complexes.py  (Step 2, rewritten to fully leverage Step 1 outputs)

What this Step2 now does differently (fully aligned with rewritten Step1):
--------------------------------------------------------------------------
1) Always prefers Ligand_<label>.allconfs.sdf and uses Step1 properties:
   - donor_ether / donor_carbonyl1 / donor_carbonyl2  (if present)
   - composite_score (chelation-aware)
   - is_best flag

2) Conformer ranking is improved:
   - primary: lowest composite_score (if available)
   - fallback: largest donor-triangle area
   - fallback: lowest ff_energy
   This means Step2 starts from Step1's "chelation-ready" conformers.

3) Donor identification is consistent and robust:
   - donors_from_props(m) first
   - then find_dga_donors(m)

4) Much better debug + failure trace:
   - prints why donors were chosen / where they came from
   - reports how many conformers were loaded and how many usable
   - index.csv includes source + donor origin + best conformer fields

5) Assembly preserves ligand connectivity and bonds in SDF:
   - uses InsertMol and a properly sized Conformer with coordinates
   - Avogadro can open SDF with bonds

Usage:
------
python build_eu_complexes.py ligands.json --ligand-sdf-dir build/ligands_sdf -o build/complexes_v5 --overwrite
python build_eu_complexes.py ligands.json --ligand-sdf-dir build/ligands_sdf --labels 1 2 3 --trials 400

Notes:
------
- Labels 2 and 11 are forced to 1:2 per your current rule.
- This script assumes Eu at origin and places ligands around it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D


# ========= Paper-guided targets (Å) =========
OA_BY_LABEL = {"1": 2.385, "2": 2.410, "11": 2.377, "13": 2.391}  # Eu–O(amide)
OE_BY_LABEL = {"1": 2.504, "2": 2.492, "11": 2.516, "13": 2.494}  # Eu–O(ether)
CL_BY_LABEL = {"1": 4.686, "2": 5.581, "11": 5.084, "13": 4.769}  # Eu···Cl outer-sphere

DEFAULT_OA = 2.395
DEFAULT_OE = 2.505
DEFAULT_CL = 4.80

WATER_O_DIST = 2.52  # placeholder inner-sphere waters (O atoms only) for 1:2 model

# ========= Sampling defaults =========
DEFAULT_TRIALS = 250
DEFAULT_TWIST_SAMPLES = 24
DEFAULT_ROLL_SAMPLES = 8
JITTER_DEG = 15.0

# ========= Soft constraints / thresholds =========
EU_CLEAR_TARGET = 2.35          # desired min(Eu–non-donor heavy) per ligand
INTER_LIG_HEAVY_TARGET = 2.00   # desired min heavy-heavy between ligands

# ========= Objective weights =========
W_DONOR = 2500.0
W_ORIENT = 200.0
W_EU_CLEAR = 600.0
W_INTER = 200.0
W_OVERLAP = 1.0


# ----------------- Utils -----------------
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def safe_filename(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    return s[:180] if len(s) > 180 else s

def has_3d(m: Chem.Mol) -> bool:
    return (m.GetNumConformers() > 0) and m.GetConformer().Is3D()

def is_skipped_class(ligand_class: str) -> bool:
    lc = (ligand_class or "").lower()
    return ("alcohol" in lc) or ("diluent" in lc) or ("modifier" in lc)

def _get_xyz(m: Chem.Mol, confId: int = 0) -> np.ndarray:
    conf = m.GetConformer(confId)
    xyz = np.zeros((m.GetNumAtoms(), 3), dtype=float)
    for i in range(m.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        xyz[i] = (float(p.x), float(p.y), float(p.z))
    return xyz

def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=float)

def _Rz(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=float)

def _Ry(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[ c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]], dtype=float)

def rot_about_axis(axis: np.ndarray, deg: float) -> np.ndarray:
    a = _unit(axis)
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    C = 1.0 - c
    return np.array([
        [c + x*x*C,     x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s,   c + y*y*C,   y*z*C - x*s],
        [z*x*C - y*s,   z*y*C + x*s, c + z*z*C]
    ], dtype=float)


# ----------------- Reading SDFs (Step1-aware) -----------------
def read_sdf_records(path: str) -> List[Chem.Mol]:
    if not os.path.exists(path):
        return []
    try:
        mols = list(Chem.SDMolSupplier(path, removeHs=False, sanitize=True))
    except Exception:
        mols = list(Chem.SDMolSupplier(path, removeHs=False, sanitize=False))
    out = []
    for m in mols:
        if m is None or m.GetNumAtoms() == 0:
            continue
        if not has_3d(m):
            continue
        out.append(m)
    return out

def read_best_from_sdf(path: str) -> Optional[Chem.Mol]:
    """
    Step1-aware best selector:
      1) is_best == 1
      2) lowest composite_score
      3) lowest ff_energy
      4) first record
    """
    mols = read_sdf_records(path)
    if not mols:
        return None

    for m in mols:
        if m.HasProp("is_best") and m.GetProp("is_best") == "1":
            return m

    best = None
    best_val = float("inf")
    for m in mols:
        if m.HasProp("composite_score"):
            try:
                v = float(m.GetProp("composite_score"))
                if v < best_val:
                    best_val = v
                    best = m
            except Exception:
                pass
    if best is not None:
        return best

    best = None
    best_e = float("inf")
    for m in mols:
        if m.HasProp("ff_energy"):
            try:
                e = float(m.GetProp("ff_energy"))
                if e < best_e:
                    best_e = e
                    best = m
            except Exception:
                pass
    return best if best is not None else mols[0]


# ----------------- Donor detection (Step1-aware) -----------------
def donors_from_props(m: Chem.Mol) -> Optional[List[int]]:
    """
    Uses Step1-written properties:
      donor_ether, donor_carbonyl1, donor_carbonyl2
    Returns [etherO, carbonylO1, carbonylO2] if valid.
    """
    try:
        if not (m.HasProp("donor_ether") and m.HasProp("donor_carbonyl1") and m.HasProp("donor_carbonyl2")):
            return None
        e = int(m.GetProp("donor_ether"))
        c1 = int(m.GetProp("donor_carbonyl1"))
        c2 = int(m.GetProp("donor_carbonyl2"))
        donors = [e, c1, c2]
        if len(set(donors)) != 3:
            return None
        if any((x < 0 or x >= m.GetNumAtoms()) for x in donors):
            return None
        if not all(m.GetAtomWithIdx(x).GetSymbol() == "O" for x in donors):
            return None
        # ether should be degree 2 typically
        if m.GetAtomWithIdx(e).GetDegree() != 2:
            # still allow, but it's suspicious
            return donors
        return donors
    except Exception:
        return None

def find_dga_donors(mol: Chem.Mol) -> Optional[List[int]]:
    """
    Graph-based fallback donor finder:
      - carbonyl O: O double bonded to C and that C single-bonded to N
      - ether O: degree-2 O along/near the carbonyl-carbon path
    Returns [ether_O, carbonyl_O1, carbonyl_O2].
    """
    carbonyl_O, carbonyl_C = [], []
    for o in mol.GetAtoms():
        if o.GetSymbol() != "O":
            continue
        for b in o.GetBonds():
            if b.GetBondType() != Chem.BondType.DOUBLE:
                continue
            c = b.GetOtherAtom(o)
            if c.GetSymbol() != "C":
                continue
            has_N = any(
                bb.GetBondType() == Chem.BondType.SINGLE and bb.GetOtherAtom(c).GetSymbol() == "N"
                for bb in c.GetBonds()
            )
            if has_N:
                carbonyl_O.append(o.GetIdx())
                carbonyl_C.append(c.GetIdx())

    if len(carbonyl_O) < 2:
        return None

    # pick closest carbonyl pair in graph distance if >2
    if len(carbonyl_O) > 2:
        best = None
        best_len = 10**9
        best_path = None
        for i in range(len(carbonyl_O)):
            for j in range(i + 1, len(carbonyl_O)):
                path = Chem.rdmolops.GetShortestPath(mol, carbonyl_C[i], carbonyl_C[j])
                if len(path) < best_len:
                    best_len = len(path)
                    best = (i, j)
                    best_path = path
        assert best is not None and best_path is not None
        i, j = best
        o1, o2 = carbonyl_O[i], carbonyl_O[j]
        cc_path = best_path
    else:
        o1, o2 = carbonyl_O[0], carbonyl_O[1]
        cc_path = Chem.rdmolops.GetShortestPath(mol, carbonyl_C[0], carbonyl_C[1])

    ether_candidates = []
    for aidx in cc_path:
        a = mol.GetAtomWithIdx(aidx)
        if a.GetSymbol() == "O" and a.GetDegree() == 2 and aidx not in (o1, o2):
            ether_candidates.append(aidx)
    if not ether_candidates:
        for a in mol.GetAtoms():
            if a.GetSymbol() == "O" and a.GetDegree() == 2 and a.GetIdx() not in (o1, o2):
                ether_candidates.append(a.GetIdx())
    if not ether_candidates:
        return None

    ether = ether_candidates[0]
    donors = [ether, o1, o2]
    return donors if len(set(donors)) == 3 else None

def get_donors_step1_aware(m: Chem.Mol) -> Tuple[Optional[List[int]], str]:
    d = donors_from_props(m)
    if d is not None:
        return d, "props"
    d = find_dga_donors(m)
    if d is not None:
        return d, "graph"
    return None, "none"

def carbonyl_carbon_for_oxygen(mol: Chem.Mol, oidx: int) -> Optional[int]:
    o = mol.GetAtomWithIdx(int(oidx))
    for b in o.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE:
            c = b.GetOtherAtom(o)
            if c.GetSymbol() == "C":
                return c.GetIdx()
    return None


# ----------------- Paper stoichiometry -----------------
def mode_for_label(label: str) -> str:
    return "1:2" if str(label) in {"2", "11"} else "1:3"


# ----------------- Extras -----------------
def place_three_chlorides(cl_dist: float, phase_deg: float = 60.0) -> List[Tuple[str, Tuple[float, float, float]]]:
    out = []
    for k in range(3):
        ang = math.radians(phase_deg + 120.0 * k)
        out.append(("Cl", (cl_dist * math.cos(ang), cl_dist * math.sin(ang), 0.0)))
    return out

def place_three_waters(wdist: float) -> List[Tuple[str, Tuple[float, float, float]]]:
    z = 0.35 * wdist
    r = math.sqrt(max(1e-8, wdist * wdist - z * z))
    out = []
    for k in range(3):
        ang = math.radians(120.0 * k)
        out.append(("O", (r * math.cos(ang), r * math.sin(ang), z)))
    return out


# ----------------- Correct shift solver using per-donor z offsets -----------------
def solve_shift_d_with_z(r: np.ndarray, z: np.ndarray, targets: np.ndarray) -> float:
    """
    After shifting ligand by d along chosen normal:
      dist_i(d) = sqrt(r_i^2 + (z_i + d)^2)
    Choose d >= 0 minimizing sum (dist_i(d) - target_i)^2.
    """
    def f(d: float) -> float:
        dist = np.sqrt(r * r + (z + d) * (z + d))
        return float(np.sum((dist - targets) ** 2))

    lo, hi = 0.0, 8.0
    for _ in range(12):
        if f(hi) < f(hi * 0.5):
            hi *= 2.0
        else:
            break

    gr = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(90):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


# ----------------- Scoring / diagnostics -----------------
def donor_error_actual(xyz: np.ndarray, ether_o: int, o1: int, o2: int, oa: float, oe: float) -> Tuple[float, Tuple[float, float, float]]:
    dE = float(np.linalg.norm(xyz[ether_o]))
    d1 = float(np.linalg.norm(xyz[o1]))
    d2 = float(np.linalg.norm(xyz[o2]))
    err = (d1 - oa) ** 2 + (d2 - oa) ** 2 + (dE - oe) ** 2
    return err, (dE, d1, d2)

def carbonyl_side_penalty(xyz: np.ndarray, carbonyl_pairs: List[Tuple[int, int]]) -> float:
    # dot((Eu-O),(C-O)) < 0 ; Eu at origin => (Eu-O)=-O
    pen = 0.0
    for oidx, cidx in carbonyl_pairs:
        O = xyz[oidx]
        C = xyz[cidx]
        dot = float(np.dot(-O, C - O))
        if dot > 0.0:
            pen += dot * dot
    return pen

def min_eu_nondonor_heavy(xyz: np.ndarray, Z: np.ndarray, donor_set: set) -> float:
    md = float("inf")
    for i in range(xyz.shape[0]):
        if int(Z[i]) <= 1:
            continue
        if i in donor_set:
            continue
        d = float(np.linalg.norm(xyz[i]))
        if d < md:
            md = d
    return md if md < float("inf") else 9.9

def min_heavy_heavy(A: np.ndarray, ZA: np.ndarray, B: np.ndarray, ZB: np.ndarray) -> float:
    Ai = A[ZA > 1]
    Bj = B[ZB > 1]
    if Ai.size == 0 or Bj.size == 0:
        return 9.9
    md = float("inf")
    for i in range(Ai.shape[0]):
        d = float(np.linalg.norm(Bj - Ai[i], axis=1).min())
        if d < md:
            md = d
    return md

def soft_overlap_penalty(A: np.ndarray, ZA: np.ndarray, B: np.ndarray, ZB: np.ndarray) -> float:
    Ai = A[ZA > 1]
    Bj = B[ZB > 1]
    if Ai.size == 0 or Bj.size == 0:
        return 0.0
    pen = 0.0
    for i in range(Ai.shape[0]):
        m = float(np.linalg.norm(Bj - Ai[i], axis=1).min())
        if m < 2.20:
            pen += (2.20 - m) ** 2
    return pen


# ----------------- Conformer fallback generation -----------------
def generate_conformers_from_smiles(smiles: str, num: int, seed: int) -> List[Chem.Mol]:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    m = Chem.AddHs(m)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = int(seed)
    ps.numThreads = 0
    cids = AllChem.EmbedMultipleConfs(m, numConfs=int(num), params=ps)
    if not cids:
        return []
    try:
        AllChem.UFFOptimizeMoleculeConfs(m, maxIters=250)
    except Exception:
        pass

    out = []
    for cid in cids:
        mi = Chem.Mol(m)
        mi.RemoveAllConformers()
        mi.AddConformer(m.GetConformer(cid), assignId=True)
        out.append(mi)
    return out


# ----------------- Ligand frame & placement -----------------
@dataclass
class LigFrame:
    centered: np.ndarray
    normal: np.ndarray
    roll_axis: np.ndarray
    ether_o: int
    o1: int
    o2: int
    carbonyl_pairs: List[Tuple[int, int]]
    Z: np.ndarray

def make_lig_frame(lig: Chem.Mol, donors: List[int]) -> LigFrame:
    ether_o, o1, o2 = donors
    xyz0 = _get_xyz(lig, 0)
    donor_xyz = xyz0[[ether_o, o1, o2], :]
    centroid = donor_xyz.mean(axis=0)
    centered = xyz0 - centroid

    d0, d1, d2 = centered[ether_o], centered[o1], centered[o2]
    n = _unit(np.cross(d1 - d0, d2 - d0))

    midCO = 0.5 * (centered[o1] + centered[o2])
    roll_axis = centered[ether_o] - midCO
    roll_axis = roll_axis - np.dot(roll_axis, n) * n
    roll_axis = _unit(roll_axis)

    carbonyl_pairs = []
    for oidx in [o1, o2]:
        cidx = carbonyl_carbon_for_oxygen(lig, oidx)
        if cidx is not None:
            carbonyl_pairs.append((oidx, cidx))

    Z = np.array([a.GetAtomicNum() for a in lig.GetAtoms()], dtype=int)
    return LigFrame(centered, n, roll_axis, ether_o, o1, o2, carbonyl_pairs, Z)

def place_ligand(frame: LigFrame, oa: float, oe: float,
                 yaw: float, tilt: float, twist: float, roll: float,
                 sign: float) -> np.ndarray:
    n0 = frame.normal * float(sign)

    donors3 = np.array([frame.centered[frame.ether_o],
                        frame.centered[frame.o1],
                        frame.centered[frame.o2]], dtype=float)

    z = donors3 @ n0
    donors_plane = donors3 - z[:, None] * n0[None, :]
    r = np.linalg.norm(donors_plane, axis=1)

    targets = np.array([oe, oa, oa], dtype=float)
    d = solve_shift_d_with_z(r, z, targets)

    xyz = frame.centered + d * n0

    R = _Rz(yaw) @ _Ry(tilt)
    xyz = xyz @ R.T
    nR = _unit((R @ n0.reshape(3, 1)).reshape(3))
    roll_axis_R = _unit((R @ frame.roll_axis.reshape(3, 1)).reshape(3))

    RR = rot_about_axis(roll_axis_R, roll)
    xyz = xyz @ RR.T
    nR = _unit((RR @ nR.reshape(3, 1)).reshape(3))

    RT = rot_about_axis(nR, twist)
    xyz = xyz @ RT.T
    return xyz


# ----------------- Builder -----------------
@dataclass
class BuildResult:
    mol: Chem.Mol
    score: float
    mode: str
    metrics: Dict[str, float]
    note: str

def _get_float_prop(m: Chem.Mol, key: str) -> Optional[float]:
    if not m.HasProp(key):
        return None
    try:
        return float(m.GetProp(key))
    except Exception:
        return None

def donor_triangle_area_from_xyz(xyz: np.ndarray, donors: List[int]) -> float:
    d0, d1, d2 = xyz[donors[0]], xyz[donors[1]], xyz[donors[2]]
    return 0.5 * float(np.linalg.norm(np.cross(d1 - d0, d2 - d0)))

def build_best_complex_for_entry(
    entry: Dict[str, Any],
    ligand_sdf_dir: str,
    trials: int,
    twist_samples: int,
    roll_samples: int,
    seed: int,
    regen_confs: bool,
    max_conformers: int,
    debug_level: int,
) -> Tuple[Optional[BuildResult], str]:

    label = str(entry.get("label_in_paper", "")).strip()
    ligand_class = (entry.get("ligand_class") or "").strip()
    smiles = entry.get("smiles", None)

    if not label:
        return None, "no_label"
    if is_skipped_class(ligand_class):
        return None, "skipped_class"

    oa = OA_BY_LABEL.get(label, DEFAULT_OA)
    oe = OE_BY_LABEL.get(label, DEFAULT_OE)
    cl = CL_BY_LABEL.get(label, DEFAULT_CL)

    allconfs = os.path.join(ligand_sdf_dir, safe_filename(f"Ligand_{label}.allconfs.sdf"))
    bestsdf  = os.path.join(ligand_sdf_dir, safe_filename(f"Ligand_{label}.sdf"))

    mols: List[Chem.Mol] = []
    src = ""
    if os.path.exists(allconfs):
        mols = read_sdf_records(allconfs)
        src = "allconfs_sdf"
    if not mols and os.path.exists(bestsdf):
        m = read_best_from_sdf(bestsdf)
        mols = [m] if (m is not None and has_3d(m)) else []
        src = "best_sdf"
    if not mols and regen_confs and isinstance(smiles, str) and smiles.strip():
        mols = generate_conformers_from_smiles(smiles.strip(), num=60, seed=seed)
        src = "regen_smiles"

    if not mols:
        return None, "missing_or_non3d_ligand"

    # Build conformer list (Step1-aware ranking)
    confs: List[Tuple[float, float, float, Chem.Mol, List[int], str]] = []
    # tuple: (rank_primary, rank_secondary, area_neg, mol, donors, donors_src)
    for m in mols:
        donors, dsrc = get_donors_step1_aware(m)
        if donors is None:
            continue
        xyz = _get_xyz(m, 0)
        area = donor_triangle_area_from_xyz(xyz, donors)

        comp = _get_float_prop(m, "composite_score")
        if comp is None:
            # if no composite_score, use -area as primary (bigger area better)
            comp = 1e9

        ffE = _get_float_prop(m, "ff_energy")
        if ffE is None:
            ffE = 1e9

        # primary: composite_score if present else huge
        # secondary: energy (lower better)
        # tertiary: -area (lower better because negative)
        confs.append((comp, ffE, -area, m, donors, dsrc))

    if not confs:
        return None, "no_donors_any_conformer"

    confs.sort(key=lambda x: (x[0], x[1], x[2]))
    confs = confs[:max(1, int(max_conformers))]

    if debug_level >= 2:
        print(f"[DBG] {label}: loaded={len(mols)} usable={len(confs)} src={src}")
        for i, (comp, ffE, area_neg, _, donors, dsrc) in enumerate(confs[:5]):
            print(f"      conf{i}: comp={comp:.3f} E={ffE:.3f} area={-area_neg:.3f} donors={donors} donors_src={dsrc}")

    mode = mode_for_label(label)
    if mode == "1:3":
        n_lig = 3
        base_angles = [0.0, 120.0, 240.0]
        base_tilts  = [25.0, -25.0, 0.0]
        extras = place_three_chlorides(cl, phase_deg=60.0)
    else:
        n_lig = 2
        base_angles = [0.0, 180.0]
        base_tilts  = [20.0, -20.0]
        extras = place_three_waters(WATER_O_DIST) + place_three_chlorides(cl, phase_deg=60.0)

    rng = random.Random(int(seed))
    twist_angles = [360.0 * k / max(1, twist_samples) for k in range(max(1, twist_samples))]
    roll_angles = [(-35.0 + 70.0 * k / max(1, (roll_samples - 1))) for k in range(max(1, roll_samples))]

    best_global = None  # (score, lig_mol, donors, placed, metrics, note)

    for ci, (comp, ffE, area_neg, lig, donors, dsrc) in enumerate(confs):
        if not has_3d(lig):
            continue

        frame = make_lig_frame(lig, donors)
        donor_set = {frame.ether_o, frame.o1, frame.o2}
        eval_count = 0

        best_score = float("inf")
        best_placed: Optional[List[np.ndarray]] = None
        best_metrics: Optional[Dict[str, float]] = None
        best_note = ""

        for _ in range(max(1, trials)):
            spin = rng.uniform(0.0, 360.0)
            placed: List[np.ndarray] = []
            score_accum = 0.0

            for k in range(n_lig):
                yaw = base_angles[k] + spin + rng.uniform(-JITTER_DEG, JITTER_DEG)
                tilt = base_tilts[k] + rng.uniform(-JITTER_DEG, JITTER_DEG)

                best_local = None  # (score, xyz, eu_clear, inter_min, d_err)
                for sign in (+1.0, -1.0):
                    for roll in roll_angles:
                        for tw in twist_angles:
                            eval_count += 1
                            xyz = place_ligand(frame, oa, oe, yaw, tilt, tw, roll, sign)

                            d_err, _ = donor_error_actual(xyz, frame.ether_o, frame.o1, frame.o2, oa, oe)
                            o_pen = carbonyl_side_penalty(xyz, frame.carbonyl_pairs)
                            eu_clear = min_eu_nondonor_heavy(xyz, frame.Z, donor_set)

                            overlap = 0.0
                            inter_min = 9.9
                            for prev in placed:
                                overlap += soft_overlap_penalty(xyz, frame.Z, prev, frame.Z)
                                inter_min = min(inter_min, min_heavy_heavy(xyz, frame.Z, prev, frame.Z))

                            eu_pen = max(0.0, EU_CLEAR_TARGET - eu_clear)
                            inter_pen = max(0.0, INTER_LIG_HEAVY_TARGET - inter_min)

                            sc = (W_DONOR * d_err) + (W_ORIENT * o_pen) + (W_OVERLAP * overlap) \
                                 + (W_EU_CLEAR * eu_pen * eu_pen) + (W_INTER * inter_pen * inter_pen)

                            if best_local is None or sc < best_local[0]:
                                best_local = (sc, xyz, eu_clear, inter_min, d_err)

                if best_local is None:
                    score_accum = float("inf")
                    break

                score_accum += best_local[0]
                placed.append(best_local[1])

            if len(placed) != n_lig:
                continue

            d_err_avg = float(np.mean([donor_error_actual(x, frame.ether_o, frame.o1, frame.o2, oa, oe)[0] for x in placed]))
            eu_min = float(min(min_eu_nondonor_heavy(x, frame.Z, donor_set) for x in placed))

            inter_min_all = 9.9
            for i in range(n_lig):
                for j in range(i + 1, n_lig):
                    inter_min_all = min(inter_min_all, float(min_heavy_heavy(placed[i], frame.Z, placed[j], frame.Z)))

            final = float(score_accum) \
                    + W_DONOR * d_err_avg \
                    + W_EU_CLEAR * max(0.0, EU_CLEAR_TARGET - eu_min) ** 2 \
                    + W_INTER * max(0.0, INTER_LIG_HEAVY_TARGET - inter_min_all) ** 2

            if final < best_score:
                best_score = float(final)
                best_placed = [p.copy() for p in placed]
                best_metrics = {
                    "donor_err_avg": d_err_avg,
                    "eu_min_non_donor_heavy": eu_min,
                    "inter_min_heavy_heavy": float(inter_min_all),
                    "oa": float(oa),
                    "oe": float(oe),
                    "cl": float(cl),
                    "poses_evaluated": float(eval_count),
                    "conf_index": float(ci),
                    "conf_comp": float(comp) if comp < 1e8 else float("nan"),
                    "conf_ff_energy": float(ffE) if ffE < 1e8 else float("nan"),
                    "conf_area": float(-area_neg),
                }
                best_note = f"src={src};donors={dsrc};conf={ci};poses={eval_count}"

        if best_placed is None or best_metrics is None:
            continue

        if best_global is None or best_score < best_global[0]:
            best_global = (best_score, lig, donors, best_placed, best_metrics, best_note)

    if best_global is None:
        return None, "build_failed_all_conformers"

    best_score, lig, donors, placed_ligs, metrics, note = best_global

    # ---- assemble final mol with connectivity preserved
    rw = Chem.RWMol()
    eu_atom = Chem.Atom("Eu")
    eu_atom.SetFormalCharge(3)
    eu_atom.SetNoImplicit(True)
    rw.AddAtom(eu_atom)

    for _ in range(n_lig):
        rw.InsertMol(lig)
    for sym, _ in extras:
        rw.AddAtom(Chem.Atom(sym))

    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)

    # Coordinates in same atom order:
    # Eu first, then each inserted ligand in full order, then extras
    positions: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    for xyz in placed_ligs:
        positions.extend([tuple(map(float, xyz[i])) for i in range(xyz.shape[0])])
    for _, pos in extras:
        positions.append(tuple(map(float, pos)))

    if len(positions) != mol.GetNumAtoms():
        return None, f"atomcount_mismatch positions={len(positions)} mol={mol.GetNumAtoms()}"

    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, (x, y, z) in enumerate(positions):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)

    mol.SetProp("_Name", f"Complex_{label}_Eu_{mode.replace(':','to')}")
    mol.SetProp("label_in_paper", label)
    mol.SetProp("mode", mode)
    mol.SetProp("score", f"{best_score:.6f}")
    mol.SetProp("note", note)
    mol.SetProp("donor_ether", str(int(donors[0])))
    mol.SetProp("donor_carbonyl1", str(int(donors[1])))
    mol.SetProp("donor_carbonyl2", str(int(donors[2])))
    for k, v in metrics.items():
        mol.SetProp(k, f"{float(v):.6f}")

    if debug_level >= 1:
        print(f"[OK] {label}: mode={mode} score={best_score:.1f} "
              f"don_err={metrics['donor_err_avg']:.4f} eu_min={metrics['eu_min_non_donor_heavy']:.2f} "
              f"inter_min={metrics['inter_min_heavy_heavy']:.2f} ({note})")

    return BuildResult(mol=mol, score=best_score, mode=mode, metrics=metrics, note=note), "ok"


def write_sdf(mol: Chem.Mol, path: str) -> None:
    w = Chem.SDWriter(path)
    w.write(mol)
    w.close()


# ----------------- Main -----------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Step2 v5: Step1-aware Eu complex builder (donors+composite_score)")
    ap.add_argument("ligands_json")
    ap.add_argument("--ligand-sdf-dir", required=True)
    ap.add_argument("-o", "--out", default="build/complexes_v5")
    ap.add_argument("--labels", nargs="*", default=None)

    ap.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    ap.add_argument("--twist-samples", type=int, default=DEFAULT_TWIST_SAMPLES)
    ap.add_argument("--roll-samples", type=int, default=DEFAULT_ROLL_SAMPLES)
    ap.add_argument("--seed", type=int, default=0xF00D)

    ap.add_argument("--regen-confs", action="store_true",
                    help="If ligand SDFs missing, regenerate conformers from SMILES in ligands.json")
    ap.add_argument("--max-conformers", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--debug-level", type=int, default=1,
                    help="0=silent, 1=OK/FAIL, 2=conformer details")

    args = ap.parse_args()

    with open(args.ligands_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    ligs = data.get("ligands", [])
    if not isinstance(ligs, list):
        print("ERROR: ligands.json must have top-level 'ligands' list.", file=sys.stderr)
        return 2

    ensure_dir(args.out)
    index_path = os.path.join(args.out, "index.csv")
    write_header = args.overwrite or not os.path.exists(index_path)

    keep = set(str(x) for x in args.labels) if args.labels else None
    ok = fail = skip = 0

    with open(index_path, "w" if args.overwrite else "a", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        if write_header:
            w.writerow([
                "label", "mode", "complex_sdf", "score",
                "donor_err_avg", "eu_min_non_donor_heavy", "inter_min_heavy_heavy",
                "conf_comp", "conf_ff_energy", "conf_area",
                "status", "note"
            ])

        for entry in ligs:
            label = str(entry.get("label_in_paper", "")).strip()
            ligand_class = (entry.get("ligand_class") or "").strip()
            if not label:
                continue
            if keep is not None and label not in keep:
                continue
            if is_skipped_class(ligand_class):
                skip += 1
                continue

            res, status = build_best_complex_for_entry(
                entry=entry,
                ligand_sdf_dir=args.ligand_sdf_dir,
                trials=args.trials,
                twist_samples=args.twist_samples,
                roll_samples=args.roll_samples,
                seed=args.seed,
                regen_confs=args.regen_confs,
                max_conformers=args.max_conformers,
                debug_level=args.debug_level,
            )

            if res is None:
                fail += 1
                if args.debug_level >= 1:
                    print(f"[FAIL] {label}: {status}")
                w.writerow([label, "", "", "", "", "", "", "", "", "", "fail", status])
                continue

            base = safe_filename(f"Complex_{label}_Eu_{res.mode.replace(':','to')}")
            out_sdf = os.path.join(args.out, base + ".sdf")

            if (not args.overwrite) and os.path.exists(out_sdf):
                skip += 1
                w.writerow([
                    label, res.mode, out_sdf, f"{res.score:.6f}",
                    f"{res.metrics['donor_err_avg']:.6f}",
                    f"{res.metrics['eu_min_non_donor_heavy']:.3f}",
                    f"{res.metrics['inter_min_heavy_heavy']:.3f}",
                    f"{res.metrics.get('conf_comp', float('nan')):.6f}",
                    f"{res.metrics.get('conf_ff_energy', float('nan')):.6f}",
                    f"{res.metrics.get('conf_area', float('nan')):.6f}",
                    "skip", "exists"
                ])
                continue

            write_sdf(res.mol, out_sdf)
            ok += 1
            w.writerow([
                label, res.mode, out_sdf, f"{res.score:.6f}",
                f"{res.metrics['donor_err_avg']:.6f}",
                f"{res.metrics['eu_min_non_donor_heavy']:.3f}",
                f"{res.metrics['inter_min_heavy_heavy']:.3f}",
                f"{res.metrics.get('conf_comp', float('nan')):.6f}",
                f"{res.metrics.get('conf_ff_energy', float('nan')):.6f}",
                f"{res.metrics.get('conf_area', float('nan')):.6f}",
                "ok", res.note
            ])

    print(f"\nDone. ok={ok} fail={fail} skipped={skip}")
    print(f"Index: {index_path}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
