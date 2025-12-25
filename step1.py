#!/usr/bin/env python3
"""
make_ligand_sdfs.py  (Step 1, rewritten)

Goal
----
Read ligands.json and generate 3D ligand SDFs that are Avogadro-friendly (explicit bonds + bond orders)
AND Step2-friendly (lots of conformers + chelation-ready "best" conformer).

Key improvements vs previous version
------------------------------------
1) Always writes BOTH:
   - Ligand_<label>.sdf            (single "best" conformer)
   - Ligand_<label>.allconfs.sdf   (all conformers as separate SDF records)

2) "Best" conformer is chosen by a composite score:
   score = E + wOO*d(Ocarbonyl1-Ocarbonyl2) + wEM*d(Oether - midpoint(carbonyls)) + wArea*(area penalty)
   This biases to chelation-ready (claw-like) conformers rather than lowest-energy extended ones.

3) Writes donor atom indices into SDF properties:
   donor_ether, donor_carbonyl1, donor_carbonyl2

4) More robust error handling + cleaner CSV index logic (overwrite works properly).

Usage
-----
  python make_ligand_sdfs.py ligands.json -o build/ligands_sdf --overwrite
  python make_ligand_sdfs.py ligands.json -o build/ligands_sdf --num-confs 120 --prune-rms 0.35

Notes
-----
- If MMFF params are missing, falls back to UFF, else no-FF.
- Keeps hydrogens (removeHs=False) for downstream QC / complex building.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D


# ----------------------------
# Defaults
# ----------------------------
DEFAULT_NUM_CONFS = 80
DEFAULT_PRUNE_RMS = 0.35
DEFAULT_SEED = 0xF00D
DEFAULT_MAX_ITERS = 400

# Chelation-aware scoring weights
DEFAULT_W_OO = 2.5    # weight for carbonyl O···O distance
DEFAULT_W_EM = 1.5    # weight for ether O to midpoint(carbonyls)
DEFAULT_W_AREA = 0.8  # penalty weight for too-small donor triangle area

MIN_DONOR_TRI_AREA = 0.25  # Å^2; below this the donor geometry is basically degenerate


# ----------------------------
# Data model
# ----------------------------
@dataclass
class LigandRecord:
    label: str
    smiles: str
    ligand_class: str
    iupac_name: Optional[str] = None
    abbreviation: Optional[str] = None
    notes: Optional[str] = None

    @staticmethod
    def from_entry(entry: Dict[str, Any]) -> Optional["LigandRecord"]:
        label = str(entry.get("label_in_paper", "")).strip()
        smiles = entry.get("smiles", None)
        ligand_class = (entry.get("ligand_class") or "").strip()

        if not label:
            return None
        if not smiles or not isinstance(smiles, str) or not smiles.strip():
            return None

        return LigandRecord(
            label=label,
            smiles=smiles.strip(),
            ligand_class=ligand_class,
            iupac_name=entry.get("iupac_name") or None,
            abbreviation=entry.get("abbreviation") or None,
            notes=entry.get("notes") or None,
        )


# ----------------------------
# Utilities
# ----------------------------
def safe_filename(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    return s[:180] if len(s) > 180 else s


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def canonical_smiles(smiles: str) -> Optional[str]:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return Chem.MolToSmiles(m, canonical=True)


def is_phase_modifier_or_skip(ligand_class: str) -> bool:
    lc = (ligand_class or "").lower()
    return ("alcohol" in lc) or ("diluent" in lc) or ("modifier" in lc)


def mol_from_smiles_sanitized(smiles: str) -> Optional[Chem.Mol]:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return m


def has_3d(m: Chem.Mol) -> bool:
    return m.GetNumConformers() > 0 and m.GetConformer().Is3D()


# ----------------------------
# Donor detection for DGA
# ----------------------------
def find_dga_donors(mol: Chem.Mol) -> Optional[List[int]]:
    """
    For DGA-like ligands:
      - carbonyl O: O double bonded to C where that C single-bonded to N (amide)
      - ether O: O with degree 2, not one of the carbonyl oxygens

    Returns [ether_O, carbonyl_O1, carbonyl_O2] or None.
    """
    carbonyl_O: List[int] = []
    carbonyl_C: List[int] = []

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

    # If >2, choose the two carbonyls whose carbonyl carbons are closest in graph distance
    if len(carbonyl_O) > 2:
        best = None
        best_len = 10**9
        for i in range(len(carbonyl_O)):
            for j in range(i + 1, len(carbonyl_O)):
                path = Chem.rdmolops.GetShortestPath(mol, carbonyl_C[i], carbonyl_C[j])
                if len(path) < best_len:
                    best_len = len(path)
                    best = (i, j)
        assert best is not None
        i, j = best
        o1, o2 = carbonyl_O[i], carbonyl_O[j]
    else:
        o1, o2 = carbonyl_O[0], carbonyl_O[1]

    ether = None
    for a in mol.GetAtoms():
        if a.GetSymbol() == "O" and a.GetDegree() == 2 and a.GetIdx() not in (o1, o2):
            ether = a.GetIdx()
            break

    if ether is None:
        return None

    donors = [ether, o1, o2]
    return donors if len(set(donors)) == 3 else None


def donor_triangle_area(conf: Chem.Conformer, a: int, b: int, c: int) -> float:
    pa = conf.GetAtomPosition(a)
    pb = conf.GetAtomPosition(b)
    pc = conf.GetAtomPosition(c)
    v1 = (pb.x - pa.x, pb.y - pa.y, pb.z - pa.z)
    v2 = (pc.x - pa.x, pc.y - pa.y, pc.z - pa.z)
    cross = (
        v1[1]*v2[2] - v1[2]*v2[1],
        v1[2]*v2[0] - v1[0]*v2[2],
        v1[0]*v2[1] - v1[1]*v2[0],
    )
    area = 0.5 * (cross[0]**2 + cross[1]**2 + cross[2]**2) ** 0.5
    return float(area)


# ----------------------------
# Conformer generation / optimization
# ----------------------------
@dataclass
class ConfScores:
    cid: int
    ff_energy: Optional[float]
    dOO: Optional[float]
    dEM: Optional[float]
    area: Optional[float]
    composite: Optional[float]
    method: str
    note: str


@dataclass
class ConformerResult:
    mol: Chem.Mol
    best_cid: int
    method: str
    scores: Dict[int, ConfScores]  # per conformer


def _minimize_mmff(mol: Chem.Mol, cid: int, max_iters: int) -> Optional[float]:
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
    if ff is None:
        return None
    ff.Minimize(maxIts=int(max_iters))
    return float(ff.CalcEnergy())


def _minimize_uff(mol: Chem.Mol, cid: int, max_iters: int) -> Optional[float]:
    ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
    if ff is None:
        return None
    ff.Minimize(maxIts=int(max_iters))
    return float(ff.CalcEnergy())


def _chelation_metrics(mol: Chem.Mol, cid: int, donors: List[int]) -> Tuple[float, float, float]:
    """
    Return (dOO, dEM, area) for this conformer:
      dOO = distance between carbonyl O's
      dEM = ether O distance to midpoint of carbonyl O's
      area = donor triangle area
    """
    ether, o1, o2 = donors
    conf = mol.GetConformer(cid)

    p1 = conf.GetAtomPosition(o1)
    p2 = conf.GetAtomPosition(o2)
    pe = conf.GetAtomPosition(ether)

    dOO = float(p1.Distance(p2))
    mid = Point3D((p1.x + p2.x) / 2.0, (p1.y + p2.y) / 2.0, (p1.z + p2.z) / 2.0)
    dEM = float(pe.Distance(mid))
    area = donor_triangle_area(conf, ether, o1, o2)
    return dOO, dEM, area


def embed_optimize_and_score(
    mol_h: Chem.Mol,
    num_confs: int,
    prune_rms: float,
    seed: int,
    max_iters: int,
    wOO: float,
    wEM: float,
    wAREA: float,
) -> Optional[ConformerResult]:
    """
    ETKDG -> minimize each conformer (MMFF else UFF else none) -> compute chelation-aware composite.
    Select best conformer by composite score (lower is better).
    """
    if mol_h.GetNumAtoms() == 0:
        return None

    # donors computed on the base graph (independent of conformer)
    donors = find_dga_donors(mol_h)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.pruneRmsThresh = float(prune_rms)
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    params.numThreads = 0

    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=int(num_confs), params=params))
    if not cids:
        return None

    mmff_ok = AllChem.MMFFHasAllMoleculeParams(mol_h)
    uff_ok = AllChem.UFFHasAllMoleculeParams(mol_h)

    if mmff_ok:
        method = "MMFF94s"
    elif uff_ok:
        method = "UFF"
    else:
        method = "NONE"

    scores: Dict[int, ConfScores] = {}
    best_cid = None
    best_comp = float("inf")

    for cid in cids:
        ff_energy: Optional[float] = None
        note = ""

        try:
            if method == "MMFF94s":
                ff_energy = _minimize_mmff(mol_h, cid, max_iters)
                if ff_energy is None:
                    note = "mmff_ff_none"
            elif method == "UFF":
                ff_energy = _minimize_uff(mol_h, cid, max_iters)
                if ff_energy is None:
                    note = "uff_ff_none"
            else:
                note = "no_ff_params"
        except Exception as e:
            note = f"minimize_error:{type(e).__name__}"

        dOO = dEM = area = None
        comp = None
        if donors is not None:
            try:
                dOO, dEM, area = _chelation_metrics(mol_h, cid, donors)
                # area penalty: if area too small, add penalty; else 0
                area_pen = 0.0
                if area < MIN_DONOR_TRI_AREA:
                    area_pen = (MIN_DONOR_TRI_AREA - area) ** 2

                # composite (lower is better)
                # If no energy, treat as 0 but keep chelation preference.
                e_term = float(ff_energy) if ff_energy is not None else 0.0
                comp = e_term + (wOO * dOO) + (wEM * dEM) + (wAREA * area_pen)
            except Exception as e:
                note = (note + ";") if note else ""
                note += f"chelation_error:{type(e).__name__}"

        scores[int(cid)] = ConfScores(
            cid=int(cid),
            ff_energy=ff_energy,
            dOO=dOO,
            dEM=dEM,
            area=area,
            composite=comp,
            method=method,
            note=note,
        )

        if comp is not None and comp < best_comp:
            best_comp = comp
            best_cid = int(cid)

    if best_cid is None:
        # fallback: just take first
        best_cid = int(cids[0])

    return ConformerResult(mol=mol_h, best_cid=best_cid, method=method, scores=scores)


# ----------------------------
# SDF annotations / writing
# ----------------------------
def annotate_common(m: Chem.Mol, rec: LigandRecord, can_smi: str) -> None:
    m.SetProp("_Name", f"Ligand_{rec.label}")
    m.SetProp("label_in_paper", rec.label)
    m.SetProp("smiles_input", rec.smiles)
    m.SetProp("smiles_canonical", can_smi)
    if rec.ligand_class:
        m.SetProp("ligand_class", rec.ligand_class)
    if rec.iupac_name:
        m.SetProp("iupac_name", rec.iupac_name)
    if rec.abbreviation:
        m.SetProp("abbreviation", rec.abbreviation)
    if rec.notes:
        m.SetProp("notes", rec.notes)


def annotate_conf(m: Chem.Mol, cs: ConfScores, donors: Optional[List[int]]) -> None:
    m.SetProp("ff_method", cs.method)
    if cs.ff_energy is not None:
        m.SetProp("ff_energy", f"{cs.ff_energy:.6f}")
    if cs.composite is not None:
        m.SetProp("composite_score", f"{cs.composite:.6f}")
    if cs.dOO is not None:
        m.SetProp("donor_dOO", f"{cs.dOO:.6f}")
    if cs.dEM is not None:
        m.SetProp("donor_dEM", f"{cs.dEM:.6f}")
    if cs.area is not None:
        m.SetProp("donor_area", f"{cs.area:.6f}")
    if cs.note:
        m.SetProp("note", cs.note)

    if donors is not None:
        m.SetProp("donor_ether", str(int(donors[0])))
        m.SetProp("donor_carbonyl1", str(int(donors[1])))
        m.SetProp("donor_carbonyl2", str(int(donors[2])))


def write_single_conformer(mol: Chem.Mol, cid: int) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = mol.GetConformer(int(cid))
    out.RemoveAllConformers()
    out.AddConformer(conf, assignId=True)
    return out


def write_ligand_outputs(
    rec: LigandRecord,
    confres: ConformerResult,
    out_best_path: str,
    out_all_path: str,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    can_smi = canonical_smiles(rec.smiles) or rec.smiles
    donors = find_dga_donors(confres.mol)

    # best = by composite score if available
    best_cs = confres.scores.get(int(confres.best_cid))
    best_E = best_cs.ff_energy if best_cs else None
    best_comp = best_cs.composite if best_cs else None
    best_dOO = best_cs.dOO if best_cs else None
    best_dEM = best_cs.dEM if best_cs else None

    # --- write best
    best_m = write_single_conformer(confres.mol, confres.best_cid)
    annotate_common(best_m, rec, can_smi)
    if best_cs:
        annotate_conf(best_m, best_cs, donors)
    best_m.SetProp("conformer_id", str(int(confres.best_cid)))
    best_m.SetProp("is_best", "1")

    w = Chem.SDWriter(out_best_path)
    w.write(best_m)
    w.close()

    # --- write all conformers (each record single conformer)
    w = Chem.SDWriter(out_all_path)
    for cid, cs in confres.scores.items():
        m = write_single_conformer(confres.mol, cid)
        annotate_common(m, rec, can_smi)
        annotate_conf(m, cs, donors)
        m.SetProp("conformer_id", str(int(cid)))
        m.SetProp("is_best", "1" if int(cid) == int(confres.best_cid) else "0")
        w.write(m)
    w.close()

    return best_E, best_comp, best_dOO, best_dEM


# ----------------------------
# Main
# ----------------------------
def run(
    ligands_json_path: str,
    out_dir: str,
    num_confs: int,
    prune_rms: float,
    seed: int,
    max_iters: int,
    overwrite: bool,
    wOO: float,
    wEM: float,
    wAREA: float,
) -> int:
    ensure_dir(out_dir)

    with open(ligands_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    entries = data.get("ligands", [])
    if not isinstance(entries, list):
        print("ERROR: ligands.json must contain a top-level key 'ligands' as a list.", file=sys.stderr)
        return 2

    index_path = os.path.join(out_dir, "index.csv")
    mode = "w" if overwrite else "a"
    write_header = overwrite or (not os.path.exists(index_path))

    ok = fail = skip = 0

    with open(index_path, mode, newline="", encoding="utf-8") as csvf:
        writer = csv.writer(csvf)
        if write_header:
            writer.writerow([
                "label",
                "ligand_best_sdf",
                "ligand_allconfs_sdf",
                "status",
                "ff_method",
                "best_energy",
                "best_composite",
                "best_dOO",
                "best_dEM",
                "num_confs_req",
                "prune_rms",
                "smiles_canonical",
                "note",
            ])

        for entry in entries:
            rec = LigandRecord.from_entry(entry)
            if rec is None:
                skip += 1
                continue
            if is_phase_modifier_or_skip(rec.ligand_class):
                skip += 1
                continue

            can_smi = canonical_smiles(rec.smiles)
            if can_smi is None:
                fail += 1
                writer.writerow([rec.label, "", "", "bad_smiles", "", "", "", "", "", num_confs, prune_rms, "", ""])
                print(f"[FAIL] {rec.label}: invalid SMILES")
                continue

            mol2d = mol_from_smiles_sanitized(rec.smiles)
            if mol2d is None:
                fail += 1
                writer.writerow([rec.label, "", "", "sanitize_failed", "", "", "", "", "", num_confs, prune_rms, can_smi, ""])
                print(f"[FAIL] {rec.label}: sanitize failed")
                continue

            mol_h = Chem.AddHs(mol2d)

            confres = embed_optimize_and_score(
                mol_h,
                num_confs=num_confs,
                prune_rms=prune_rms,
                seed=seed,
                max_iters=max_iters,
                wOO=wOO,
                wEM=wEM,
                wAREA=wAREA,
            )
            if confres is None:
                fail += 1
                writer.writerow([rec.label, "", "", "embed_failed", "", "", "", "", "", num_confs, prune_rms, can_smi, ""])
                print(f"[FAIL] {rec.label}: conformer embedding failed")
                continue

            base = safe_filename(f"Ligand_{rec.label}")
            out_best = os.path.join(out_dir, base + ".sdf")
            out_all = os.path.join(out_dir, base + ".allconfs.sdf")

            if (not overwrite) and (os.path.exists(out_best) or os.path.exists(out_all)):
                skip += 1
                writer.writerow([rec.label, out_best, out_all, "exists_skipped", confres.method, "", "", "", "",
                                 num_confs, prune_rms, can_smi, ""])
                print(f"[SKIP] {rec.label}: outputs exist")
                continue

            try:
                best_E, best_comp, best_dOO, best_dEM = write_ligand_outputs(rec, confres, out_best, out_all)

                ok += 1
                e_str = f"{best_E:.4f}" if best_E is not None else "NA"
                c_str = f"{best_comp:.4f}" if best_comp is not None else "NA"
                dOO_str = f"{best_dOO:.3f}" if best_dOO is not None else "NA"
                print(f"[OK]  {rec.label}: wrote {os.path.basename(out_best)} + .allconfs | {confres.method} E={e_str} comp={c_str} dOO={dOO_str}")

                writer.writerow([
                    rec.label,
                    out_best,
                    out_all,
                    "ok",
                    confres.method,
                    f"{best_E:.6f}" if best_E is not None else "",
                    f"{best_comp:.6f}" if best_comp is not None else "",
                    f"{best_dOO:.6f}" if best_dOO is not None else "",
                    f"{best_dEM:.6f}" if best_dEM is not None else "",
                    num_confs,
                    prune_rms,
                    can_smi,
                    "",
                ])
            except Exception as e:
                fail += 1
                writer.writerow([rec.label, out_best, out_all, f"write_failed:{type(e).__name__}", confres.method, "", "", "", "",
                                 num_confs, prune_rms, can_smi, str(e)])
                print(f"[FAIL] {rec.label}: write failed ({e})")

    print(f"\nDone. ok={ok} failed={fail} skipped={skip}")
    print(f"Index: {index_path}")
    return 0 if fail == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 3D ligand SDFs from ligands.json (chelation-aware best conformer)")
    ap.add_argument("ligands_json", help="Path to ligands.json")
    ap.add_argument("-o", "--out", default="build/ligands_sdf", help="Output folder for SDFs")

    ap.add_argument("--num-confs", type=int, default=DEFAULT_NUM_CONFS, help="Number of conformers to embed")
    ap.add_argument("--prune-rms", type=float, default=DEFAULT_PRUNE_RMS, help="RMS pruning threshold (Å)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for embedding")
    ap.add_argument("--max-iters", type=int, default=DEFAULT_MAX_ITERS, help="FF minimize iterations per conformer")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs + index.csv")

    ap.add_argument("--wOO", type=float, default=DEFAULT_W_OO, help="Chelation weight for carbonyl O···O distance")
    ap.add_argument("--wEM", type=float, default=DEFAULT_W_EM, help="Chelation weight for ether O to midpoint(carbonyls)")
    ap.add_argument("--wAREA", type=float, default=DEFAULT_W_AREA, help="Penalty weight for too-small donor area")
    args = ap.parse_args()

    return run(
        ligands_json_path=args.ligands_json,
        out_dir=args.out,
        num_confs=args.num_confs,
        prune_rms=args.prune_rms,
        seed=args.seed,
        max_iters=args.max_iters,
        overwrite=args.overwrite,
        wOO=args.wOO,
        wEM=args.wEM,
        wAREA=args.wAREA,
    )


if __name__ == "__main__":
    raise SystemExit(main())
