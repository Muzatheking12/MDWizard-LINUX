"""
This module handles the creation and parameterization of molecular systems for OpenMM simulations.

*** MODIFIED to fix slow forcefield parameterization ***

WHY THE ORIGINAL VERSION WAS SLOW:
    The original `parameterize_openff_system()` built ONE OpenFF Topology
    containing the protein PLUS every individual water molecule (each water
    is its own OpenFF `Molecule` object), then ran
    `ForceField(...).create_interchange(top)` on the whole thing. SMIRNOFF
    parameterizes by chemical perception (SMARTS/substructure matching),
    which has to run per-molecule. For a protein (one huge molecule via
    from_pdb's bond perception) plus thousands of individual water
    molecules, this is dramatically slower than a template/residue-name
    lookup -- this is a documented, general characteristic of running
    SMIRNOFF over full biomolecular systems, not something specific to any
    one machine or install.

WHAT CHANGED:
    - Protein + water + ions are now parameterized with a plain OpenMM
      `app.ForceField` (amber14-all.xml + a water xml from config, e.g.
      amber14/tip3pfb.xml) via residue-template lookup. This is orders of
      magnitude faster for thousands of atoms.
    - The ligand ALONE is still parameterized with OpenFF/SMIRNOFF
      (config["ff_small_molecule_openff"], e.g. "openff-2.0.0.offxml"),
      since that's exactly the domain SMIRNOFF is fast and good at (tens of
      atoms, one molecule).
    - The two resulting OpenMM `System` objects are merged by hand into one
      final System (`_merge_systems`), instead of building everything
      through a single OpenFF Interchange.
    - The ligand-clash-removal step (originally done at the OpenFF-molecule
      level, using `len(molecule.atoms) >= 50` to tell "the protein" apart
      from "one water/ion") is now done via connected-component analysis on
      the OpenMM topology's bond graph, which gives the same grouping
      (bonded protein residues form one big component; each water/ion is
      its own small component) without needing OpenFF Topology machinery.
    - `ff_protein_openff` (the SMIRNOFF-ported ff14sb protein force field)
      is no longer used. `ff_protein` and `ff_water` (plain OpenMM xml
      names, already present in your config per the README) are used
      instead.
    - Output file paths/names are UNCHANGED (path_openff_interchange,
      path_openmm_topology, path_openmm_system) so downstream steps that
      read those files should keep working. NOTE: path_openff_interchange
      now holds a plain OpenMM-written PDB rather than an
      Interchange.to_pdb() PDB -- contents/atom order are equivalent, but if
      any downstream code specifically calls OpenFF `Interchange` methods on
      this file's contents, that call site will need updating too. Flag
      this to me (share run_energy_minimization.py / run_simulation.py) if
      anything downstream breaks.

ASSUMPTIONS (please confirm against your actual config.py if something
doesn't match):
    - config["ff_protein"]              -> e.g. "amber14-all.xml"
    - config["ff_water"]                -> e.g. "amber14/tip3pfb.xml"
    - config["ff_small_molecule_openff"] -> e.g. "openff-2.0.0.offxml"
    - config["path_protein_solvated"]   -> PDB of protein+water+ions, NO
      ligand/cofactors, WITH periodic box vectors (CRYST1 record) written
      by your solvation step.

COFACTORS (e.g. FAD, FMN):
    You provide your own correctly-bonded SDF for each cofactor via:

        config["cofactor_sdfs"] = {
            "FAD": "/path/to/fad.sdf",
            "FMN": "/path/to/fmn.sdf",
        }
        config["cofactor_charge_method"] = "gasteiger"  # default; see below

    run_solvation.py reads the SAME dict's keys to know which residue
    names to strip out of the protein before solvation (see
    run_solvation.py's `_remove_cofactor_residues`), so there's one single
    source of truth and nothing to keep in sync.

    This file:
      1. Loads each cofactor SDF via `cofactor_util.load_cofactor_molecules()`,
         which assigns partial charges using config["cofactor_charge_method"]
         (default: "gasteiger" -- fast, empirical, no QM). This is
         DELIBERATELY separate from ligand_util.prepare_ligand_from_sdf()'s
         AM1-BCC, since AM1-BCC (via AmberTools' sqm) can be impractically
         slow for a large cofactor like FAD (86 heavy+H atoms) -- this was
         confirmed to hang in practice. If you want AM1-BCC-quality charges
         without the slowdown, install openff-nagl + openff-nagl-models and
         set cofactor_charge_method to your NAGL model's charge method name.
      2. Removes any water/ion that now clashes with where the ligand
         and/or cofactor(s) sit (since they were all excluded from the
         system during solvation).
      3. Parameterizes each cofactor with SMIRNOFF and merges it into the
         final System as its own segment, right alongside the ligand.

    No SMILES, no downloaded reference structures, no RDKit bond-order
    guessing -- whatever bonds/formal charges/coordinates are in the SDF
    you provide are used as-is.
"""

# Standard library imports
import json
import os
import pickle
import warnings
import logging

import numpy as np

# Third-party imports
from openmm import unit as omm_unit
from openmm import (
    System,
    Vec3,
    HarmonicBondForce,
    HarmonicAngleForce,
    PeriodicTorsionForce,
    NonbondedForce,
    CMAPTorsionForce,
    CMMotionRemover,
    XmlSerializer,
    TwoParticleAverageSite,
    ThreeParticleAverageSite,
    OutOfPlaneSite,
    LocalCoordinatesSite,
)
from openmm.app import PDBFile, Modeller, ForceField as OpenMMForceField, PME, HBonds

from openff.toolkit import Molecule, ForceField as SMIRNOFFForceField
from openff.units import unit as off_unit

# Custom imports
from MDwizard.utils.fileparser import time_tracker
from MDwizard.utils import ligand_util
from MDwizard.utils import cofactor_util
from MDwizard.utils import info_logger

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Helper Functions
# --------------------------------------------------------------------------


def _connected_components(topology):
    """
    Group atoms into connected components using the topology's bond graph
    (union-find). Mirrors the old OpenFF "one molecule per connected bonded
    group" behavior: the whole protein (bonded backbone) forms one big
    component, while each unbonded water/ion is its own tiny component.
    Returns a list of lists of atom indices.
    """
    n = topology.getNumAtoms()
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for bond in topology.bonds():
        union(bond.atom1.index, bond.atom2.index)

    # 4-/5-point water models (tip4pfb, opc, tip5p, ...) contain extra
    # particles (virtual sites such as "M") that have NO bond to the rest of
    # the molecule, so the bond graph alone would make each one its own
    # 1-atom "molecule". remove_clashing_solvent() could then delete the
    # M site without its O/H atoms (or the reverse), leaving a water the
    # force field can no longer build. Keep every water residue in one
    # component regardless of bonds.
    for residue in topology.residues():
        if residue.name in WATER_RESNAMES:
            atoms_in_residue = list(residue.atoms())
            for other in atoms_in_residue[1:]:
                union(atoms_in_residue[0].index, other.index)

    groups = {}
    for atom in topology.atoms():
        root = find(atom.index)
        groups.setdefault(root, []).append(atom.index)
    return list(groups.values())


def _to_nm_array(positions) -> np.ndarray:
    """
    Convert a position sequence into a plain (N, 3) numpy array of floats.

    Robust to the underlying representation varying across
    openmm/openff-toolkit versions: sometimes iterating an OpenMM Quantity
    of positions yields Vec3 objects (has .x/.y/.z AND supports indexing),
    and sometimes it yields raw numpy rows (indexing only, no .x/.y/.z).
    Indexing (v[0], v[1], v[2]) works for both, so we use that exclusively
    rather than attribute access.
    """
    return np.array([[float(v[0]), float(v[1]), float(v[2])] for v in positions])


def _conformer_positions_nm(mol) -> np.ndarray:
    """
    Get an OpenFF Molecule's first conformer as a plain (N, 3) numpy array,
    in nanometers, with NO units attached.

    Deliberately bypasses `conformer.to_openmm()`: across different
    openff-toolkit/openff-units versions, that conversion has been observed
    to sometimes leave positions nested inside nested Quantity objects
    instead of returning plain floats/Vec3s (e.g. "Quantity.__float__
    returned non-float"). Going straight through OpenFF's own pint-based
    unit API (`.m_as(...)`) sidesteps that interop entirely and always
    returns a plain numpy array.
    """
    conf = mol.conformers[0]
    arr = conf.m_as(off_unit.nanometer)
    return np.asarray(arr, dtype=float)


def _conformer_positions_openmm(mol):
    """
    Get an OpenFF Molecule's first conformer as an OpenMM-compatible
    Quantity (list of Vec3, in nanometers), built manually from a clean
    numpy array (see `_conformer_positions_nm`) rather than via
    `conformer.to_openmm()`, for the same robustness reasons.
    """
    arr = _conformer_positions_nm(mol)
    return [Vec3(*row) for row in arr] * omm_unit.nanometer


def _build_named_topology(mol: Molecule, resname: str):
    """
    Convert an OpenFF Molecule to an OpenMM Topology with every residue
    explicitly renamed to `resname`, instead of whatever generic default
    name `Molecule.to_topology().to_openmm()` assigns (observed in practice
    to default to "UNK" for both the ligand AND every cofactor alike --
    i.e. indistinguishable by residue name as things stood before this).

    Naming scheme used by callers below:
      - The docking ligand (config["path_ligand"]) -> "LIG"
      - Every cofactor (config["cofactor_sdfs"])    -> "UNK"
    This keeps the ligand uniquely selectable (downstream tools like
    ante-MMPBSA.py pick "the ligand" purely by a residue-name mask, e.g.
    `-n :LIG`), while cofactors are deliberately grouped under the same
    generic "UNK" name as each other -- they just need to NOT be "LIG" (so
    they aren't mistaken for the ligand and pulled into that group when
    splitting the complex), not to be distinguishable from one another.
    Note this means "UNK" now covers two different things again
    (cofactors, and any genuinely-unresolved protein residue) -- harmless
    for ligand/cofactor selection purposes, but keep that overlap in mind
    if you ever need to log/select cofactors specifically by name.

    Renaming is done directly on the resulting OpenMM Topology's
    Residue.name (a plain, stable OpenMM attribute) rather than via OpenFF
    atom metadata + hoping `.to_openmm()` respects it -- more robust, given
    version-dependent quirks we've already hit elsewhere with
    `.to_openmm()` conversions.

    Note: standard PDB format's resName field is 3 characters. Both "LIG"
    and "UNK" are exactly 3 chars, so no truncation risk here.
    """
    if len(resname) > 3:
        logger.warning(
            f"Residue name '{resname}' is longer than the standard PDB 3-character "
            f"field; fine for the OpenMM System/Topology used here, but could be "
            f"truncated if ever written out as strict PDB text."
        )
    topology = mol.to_topology().to_openmm()
    for residue in topology.residues():
        residue.name = resname
    return topology


def _deduplicate_pdb_ids(topology):
    """
    Walk the ENTIRE topology (every chain, in order) and guarantee every
    atom ends up with a unique (chain.id, residue.id, atom.name) triple --
    the exact combination OpenMM's own PDB reader uses to decide two atom
    records are "the same atom" and silently merge/drop the surplus on
    re-read.

    WHY THIS IS NEEDED, GENERALLY (not just for the ligand/cofactor case
    _assign_unique_chain_id targeted): with keepIds=True (required so the
    PROTEIN's real residue numbering survives -- see run_solvation.py's
    PDBFile.writeFile() call), nothing along the way actively prevents
    a LATER-added chain/residue from landing on the exact same
    (chain, resid) as something already present. The clearest concrete
    way this bites: a water molecule's oxygen atom is literally named
    "O" -- the exact same atom name every protein backbone residue also
    uses for its carbonyl oxygen. addSolvent() (run_solvation.py) has no
    visibility into what chain ID / residue numbers the protein already
    used when it builds its own water chain, so if any water residue's
    (chain, resid) happens to coincide with ANY pre-existing protein
    residue's (chain, resid), their "O" atoms collide exactly the way
    OpenMM's reader treats as a duplicate record -- producing the "OpenMM
    System/Topology N, Saved PDB N-3" (or whatever small number) symptom,
    for what looks like an essentially random handful of residues rather
    than something tied to any one specific step.

    Atoms are iterated in the topology's own existing order -- protein
    residues always come first (added via PDBFixer before anything else
    in this pipeline), so whichever residue is encountered FIRST for a
    given (chain.id, residue.id) always keeps its id completely
    untouched. Only a LATER chain/residue that collides with something
    already seen gets bumped to a fresh, guaranteed-unique residue id
    within its OWN chain -- so this can only ever renumber something
    added after the fact (water/ion/ligand/cofactor), never the protein's
    real numbering.
    """
    chains = list(topology.chains())

    # Pass 1: collect the FULL set of resid strings already in use, per
    # chain, BEFORE any reassignment -- so a duplicate never gets bumped
    # onto a slot some LATER, not-yet-visited residue legitimately keeps.
    # (An earlier version of this function picked "the next free slot
    # seen so far" instead, which could steal a slot a not-yet-visited
    # residue needed, turning one real collision into a new one --
    # fixed by reserving every original id upfront instead.)
    used_ids_per_chain = {}
    for chain in chains:
        s = used_ids_per_chain.setdefault(chain.id, set())
        for residue in chain.residues():
            s.add(residue.id)

    seen_chain_residue_ids = set()   # (chain.id, residue.id)
    seen_full_keys = set()           # (chain.id, residue.id, atom.name)
    n_renumbered = 0

    for chain in chains:
        for residue in chain.residues():
            atom_names = [a.name for a in residue.atoms()]
            key = (chain.id, residue.id)
            full_keys = [(chain.id, residue.id, name) for name in atom_names]

            collides = key in seen_chain_residue_ids or any(k in seen_full_keys for k in full_keys)
            if collides:
                used = used_ids_per_chain[chain.id]
                candidate = 1
                while str(candidate) in used:
                    candidate += 1
                residue.id = str(candidate)
                used.add(str(candidate))
                n_renumbered += 1
                key = (chain.id, residue.id)
                full_keys = [(chain.id, residue.id, name) for name in atom_names]

            seen_chain_residue_ids.add(key)
            seen_full_keys.update(full_keys)

    if n_renumbered:
        logger.info(
            f"_deduplicate_pdb_ids: renumbered {n_renumbered} residue(s) to resolve "
            f"(chain, residue, atom name) collisions that would otherwise cause "
            f"OpenMM's PDB reader to silently merge/drop atoms on re-read "
            f"(protein numbering is never touched by this -- only later-added "
            f"water/ion/ligand/cofactor residues are ever eligible to be bumped)."
        )
    return n_renumbered


def _assign_unique_chain_id(modeller: Modeller, chain):
    """
    Give `chain` (a chain just appended to `modeller.topology` via
    modeller.add()) a chain ID guaranteed not to collide with any OTHER
    chain already in the topology.

    WHY THIS IS NECESSARY: Modeller.add() gives a freshly appended
    chain/residue its own small auto-incrementing ID (typically starting
    back at "A"/"1"), with no awareness of what IDs already exist
    elsewhere in the target topology it's being merged into. That's
    harmless as long as whatever eventually WRITES the PDB is also free
    to renumber everything to guarantee uniqueness (OpenMM's default,
    keepIds=False). But run_solvation.py/run_energy_minimization.py's
    PDBFile.writeFile() calls now use keepIds=True (needed so the
    PROTEIN's real residue numbers survive end-to-end instead of being
    discarded) -- and with that, a newly-added ligand/cofactor chain
    landing on the SAME chain ID as an already-existing one produces two
    atoms sharing the exact (chain, resSeq, atom name) once written. That
    is not just a cosmetic label collision: OpenMM's OWN PDB READER
    treats matching (chain, resSeq, atom name) records as duplicates of
    the SAME atom and merges them on read, silently dropping the surplus.
    That's exactly what produced "OpenMM System / Topology: 39803, Saved
    PDB: 39800" -- 3 atoms lost to this collision on re-parsing the file
    validate_system_consistency() itself reads back in, not any real
    inconsistency in the System or Topology objects in memory.

    Only the CHAIN id needs to be made globally unique here -- a fresh
    ligand/cofactor chain from _build_named_topology() contains just one
    residue, so once its chain id can't collide with anything else, that
    residue's own id trivially can't either.
    """
    existing_ids = {c.id for c in modeller.topology.chains() if c is not chain}
    for candidate_ord in range(ord('A'), ord('Z') + 1):
        candidate = chr(candidate_ord)
        if candidate not in existing_ids:
            chain.id = candidate
            return
    for candidate_ord in range(ord('a'), ord('z') + 1):
        candidate = chr(candidate_ord)
        if candidate not in existing_ids:
            chain.id = candidate
            return
    # Extremely unlikely (>52 chains already in the topology), but fall
    # back to a guaranteed-unique multi-character id rather than silently
    # leaving a collision in place.
    n = 0
    while True:
        candidate = f"X{n}"
        if candidate not in existing_ids:
            chain.id = candidate
            return
        n += 1


WATER_RESNAMES = {"HOH", "WAT", "TIP3", "TIP4", "TIP5", "SOL", "SPC"}


def _protected_waters_sidecar_path(path_protein_solvated):
    """
    Derive the sidecar JSON path recording which HOH residues in
    `path_protein_solvated` are original/crystallographic waters, as
    opposed to bulk solvent added by addSolvent(). Must match
    run_solvation.py's copy of this same function exactly, since that file
    is what actually writes the sidecar -- this one only reads it back.
    Override by setting config["path_protected_waters"] explicitly in both
    places if you'd rather not rely on the derived default.
    """
    base, _ext = os.path.splitext(path_protein_solvated)
    return base + ".protected_waters.json"


def load_protected_water_keys(path):
    """
    Read the protected-waters sidecar (written by run_solvation.py's
    `_write_protected_waters`) and return a set of (chain_id, residue_id)
    keys identifying every original/crystallographic water that should be
    exempt from the clash-removal sweeps below.

    Returns an empty set (with a warning, not an error) if the sidecar is
    missing -- e.g. an older solvated PDB produced before this protection
    existed -- so this pipeline keeps running, just without the extra
    protection, rather than hard-failing on an optional safety feature.
    """
    if not path or not os.path.exists(path):
        logger.warning(
            f"No protected-waters sidecar found at {path!r} -- proceeding "
            f"without water protection (any HOH, including original "
            f"crystallographic waters, may be deleted by clash removal "
            f"below if it happens to overlap the re-added ligand/cofactor "
            f"or another water)."
        )
        return set()

    with open(path) as f:
        entries = json.load(f)

    keys = {(e["chain_id"], e["residue_id"]) for e in entries}
    logger.info(
        f"Loaded {len(keys)} protected (crystallographic) water residue key(s) "
        f"from {path}"
    )
    return keys


def remove_clashing_solvent(modeller: Modeller, ligand_positions, radius_nm: float,
                             water_resnames=WATER_RESNAMES, protected_residue_keys=None):
    """
    Delete WATER molecules that clash with the ligand, WITHOUT removing any
    part of the protein AND WITHOUT removing ions. A "molecule" here is a
    connected component of the bond graph with < 50 atoms (same threshold
    the original OpenFF-based code used) -- individual waters/ions are
    always their own component; the protein (bonded backbone) is one large
    component and is therefore always safe from this filter regardless of
    how close a residue is to the ligand.

    Only components whose residue name is in `water_resnames` are eligible
    for removal at all -- a structural/catalytic ion (e.g. Mg2+, Zn2+) is
    very often legitimately close to the ligand it coordinates
    (~2.0-2.2 A), which is inside a typical clash radius; treating "close
    to ligand" as "must be an accidental solvent clash" would delete
    exactly the ions that are supposed to be there. Every ion (structural
    AND the Na+/Cl- neutralizing ions added by addSolvent) is protected
    from this sweep regardless of distance to the ligand.

    `protected_residue_keys` (a set of (chain.id, residue.id) tuples, from
    load_protected_water_keys) gets the SAME treatment as ions: a water
    whose key is in this set is skipped entirely, even if it geometrically
    clashes with the ligand/cofactor position. These are the original
    crystallographic waters carried through from the input structure (see
    run_solvation.py's _snapshot_protected_waters) -- without this,
    exactly the waters most likely to matter (ones sitting in the binding
    pocket, near where the ligand goes) would be exactly the ones this
    sweep deletes first.
    """
    protected_residue_keys = protected_residue_keys or set()

    positions_nm = modeller.positions.value_in_unit(omm_unit.nanometer)
    positions_arr = _to_nm_array(positions_nm)
    ligand_arr = _to_nm_array(ligand_positions)

    components = _connected_components(modeller.topology)
    atoms = list(modeller.topology.atoms())

    to_delete = []
    n_checked = 0
    n_protected_spared = 0
    for indices in components:
        if len(indices) >= 50:
            continue  # protein-sized molecule; never touch it
        first_atom = atoms[indices[0]]
        if first_atom.residue.name not in water_resnames:
            continue  # not water (i.e. an ion) -- protected, skip entirely
        residue = first_atom.residue
        residue_key = (residue.chain.id, residue.id)
        n_checked += 1
        comp_positions = positions_arr[indices]
        diffs = comp_positions[:, None, :] - ligand_arr[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        if dists.min() < radius_nm:
            if residue_key in protected_residue_keys:
                n_protected_spared += 1
                continue
            to_delete.extend(atoms[i] for i in indices)

    if to_delete:
        modeller.delete(to_delete)

    logger.info(
        f"Clash removal: checked {n_checked} water molecule(s), "
        f"removed {len(to_delete)} atom(s) clashing with the ligand (radius={radius_nm} nm) "
        f"-- ions are never touched by this step"
    )
    if n_protected_spared:
        logger.warning(
            f"{n_protected_spared} protected (crystallographic) water residue(s) "
            f"clashed with the re-added ligand/cofactor within {radius_nm} nm but were "
            f"kept anyway because they're marked protected. Double-check these "
            f"positions -- a protected water that badly overlaps the ligand can still "
            f"cause simulation instability even though it's intentionally being kept."
        )
    return modeller


def remove_self_clashing_waters(modeller: Modeller, min_dist_nm: float = 0.20,
                                 water_resnames=WATER_RESNAMES, protected_residue_keys=None):
    """
    Additional safety net alongside `remove_clashing_solvent`: catches
    waters that aren't close to the ligand/cofactor at all, but ended up
    packed too tightly against OTHER waters (e.g. left behind in an
    awkwardly-shaped cavity vacated by a removed cofactor). Compares only
    oxygen-to-oxygen distances between different waters -- H...H/H...O
    distances of 1.7-2.0 A between different waters are normal hydrogen-bond
    geometry, not a clash, so hydrogens are deliberately excluded here.
    An O...O distance this short (default 0.20 nm) is a genuine, unambiguous
    overlap (normal O...O even in a tight hydrogen bond is ~2.7-2.9 A).

    Deletes one water from each clashing pair until no non-bonded
    water-water oxygen contact remains below `min_dist_nm`. Only ever
    removes water; never touches protein, ligand, cofactor, or ions.

    `protected_residue_keys` gets the same protection as in
    `remove_clashing_solvent`: for any clashing pair, the UNPROTECTED
    residue is always the one deleted, regardless of index. If BOTH
    residues in a pair are protected, neither is deleted -- this is a
    genuine geometric overlap between two waters we've been told to keep,
    which this function can't resolve without violating that protection,
    so it's surfaced as a warning for manual review instead of silently
    picking one to remove.
    """
    protected_residue_keys = protected_residue_keys or set()

    try:
        from scipy.spatial import cKDTree
    except ImportError:
        logger.warning(
            "scipy not available -- skipping water-water self-clash scrub."
        )
        return modeller

    positions_arr = _to_nm_array(modeller.positions.value_in_unit(omm_unit.nanometer))
    atoms = list(modeller.topology.atoms())

    water_o_idx = np.array(
        [i for i, a in enumerate(atoms)
         if a.residue.name in water_resnames and not a.name.upper().startswith("H")]
    )
    if water_o_idx.size == 0:
        return modeller

    water_o_positions = positions_arr[water_o_idx]
    residue_of_water_o = [atoms[i].residue for i in water_o_idx]

    def _is_protected(residue):
        return (residue.chain.id, residue.id) in protected_residue_keys

    tree = cKDTree(water_o_positions)
    pairs = tree.query_pairs(r=min_dist_nm, output_type="ndarray")

    residues_to_delete = set()
    n_clashing_pairs = 0
    both_protected_pairs = []
    for i, j in pairs:
        res_i, res_j = residue_of_water_o[i], residue_of_water_o[j]
        if res_i is res_j:
            continue
        n_clashing_pairs += 1

        i_protected, j_protected = _is_protected(res_i), _is_protected(res_j)
        if i_protected and j_protected:
            both_protected_pairs.append((res_i, res_j))
            continue  # can't resolve this without deleting a protected water
        elif i_protected:
            residues_to_delete.add(res_j)
        elif j_protected:
            residues_to_delete.add(res_i)
        else:
            residues_to_delete.add(res_j if res_j.index > res_i.index else res_i)

    if residues_to_delete:
        atoms_to_delete = [a for r in residues_to_delete for a in r.atoms()]
        modeller.delete(atoms_to_delete)

    logger.info(
        f"Water-water self-clash scrub (O...O only): found {n_clashing_pairs} clashing "
        f"water-water oxygen pair(s) below {min_dist_nm} nm, removed {len(residues_to_delete)} "
        f"water molecule(s) to resolve them"
    )
    if both_protected_pairs:
        logger.warning(
            f"{len(both_protected_pairs)} clashing water-water pair(s) had BOTH residues "
            f"protected -- neither was deleted, so this geometric overlap (O...O < "
            f"{min_dist_nm} nm) is still present in the output and should be reviewed "
            f"manually: "
            f"{[(r1.chain.id, r1.id, r2.chain.id, r2.id) for r1, r2 in both_protected_pairs]}"
        )
    return modeller


def _get_nonbonded_force(system: System):
    for f in system.getForces():
        if isinstance(f, NonbondedForce):
            return f
    return None


def _remap_virtual_site(site, remap):
    """
    Rebuild an OpenMM virtual site with every constituent particle index
    passed through `remap` (old index in the source System -> index in the
    merged System). Weights/local coordinates are copied unchanged.

    A virtual site is defined purely by (a) which particles it is placed
    from and (b) the weights; so a faithful copy needs exactly those two
    things, with (a) renumbered.
    """
    n = site.getNumParticles()
    p = [remap(site.getParticle(k)) for k in range(n)]

    if isinstance(site, TwoParticleAverageSite):
        return TwoParticleAverageSite(p[0], p[1], site.getWeight(0), site.getWeight(1))
    if isinstance(site, ThreeParticleAverageSite):
        return ThreeParticleAverageSite(
            p[0], p[1], p[2], site.getWeight(0), site.getWeight(1), site.getWeight(2)
        )
    if isinstance(site, OutOfPlaneSite):
        return OutOfPlaneSite(
            p[0], p[1], p[2], site.getWeight12(), site.getWeight13(), site.getWeightCross()
        )
    if isinstance(site, LocalCoordinatesSite):
        args = (
            site.getOriginWeights(), site.getXWeights(),
            site.getYWeights(), site.getLocalPosition(),
        )
        try:
            return LocalCoordinatesSite(p, *args)          # OpenMM >= 8: any number of particles
        except (TypeError, ValueError, NotImplementedError):
            return LocalCoordinatesSite(p[0], p[1], p[2], *args)   # older: exactly 3 particles
    raise NotImplementedError(
        f"Unsupported virtual site type {type(site).__name__}; "
        f"add a case to _remap_virtual_site."
    )


def _merge_systems(segments, box_vectors, nonbonded_cutoff_nm=1.0):
    """
    Build a single merged OpenMM System from an ordered list of
    (source_system, local_atom_indices) segments. Particles appear in the
    merged system in exactly the concatenated order given.

    Handles: particle masses, virtual sites (all four OpenMM types, rebuilt
    with renumbered constituent particles), NonbondedForce (particle params +
    exceptions), HarmonicBondForce, HarmonicAngleForce, PeriodicTorsionForce,
    CMAPTorsionForce (maps copied with an offset so several source systems
    can each bring their own), and distance Constraints (e.g. from
    constraints=HBonds).

    Any OTHER force type found in a source system raises NotImplementedError
    instead of being skipped: a silently dropped force is a different force
    field, which is far worse than a crash. (CMMotionRemover is ignored on
    purpose; a fresh one is added to the merged system.)
    """
    merged = System()
    merged.setDefaultPeriodicBoxVectors(*box_vectors)

    bond_force = HarmonicBondForce()
    angle_force = HarmonicAngleForce()
    torsion_force = PeriodicTorsionForce()
    nonbonded_force = NonbondedForce()
    nonbonded_force.setNonbondedMethod(NonbondedForce.PME)
    nonbonded_force.setCutoffDistance(nonbonded_cutoff_nm * omm_unit.nanometer)
    nonbonded_force.setEwaldErrorTolerance(0.0005)
    nonbonded_force.setUseDispersionCorrection(True)
    cmap_force = CMAPTorsionForce()

    # ForceField.createSystem marks bonded forces as periodic whenever the
    # nonbonded method is periodic; a hand-built force defaults to NOT
    # periodic. Match createSystem so merged and native systems behave alike.
    for force in (bond_force, angle_force, torsion_force, cmap_force):
        if hasattr(force, "setUsesPeriodicBoundaryConditions"):
            force.setUsesPeriodicBoundaryConditions(True)

    index_map = {}

    for system, indices in segments:
        nb = _get_nonbonded_force(system)
        for i in indices:
            new_index = merged.getNumParticles()
            merged.addParticle(system.getParticleMass(i))
            index_map[(id(system), i)] = new_index
            if nb is not None:
                charge, sigma, epsilon = nb.getParticleParameters(i)
            else:
                charge, sigma, epsilon = (
                    0.0 * omm_unit.elementary_charge,
                    0.1 * omm_unit.nanometer,
                    0.0 * omm_unit.kilojoule_per_mole,
                )
            nonbonded_force.addParticle(charge, sigma, epsilon)

    def new_idx(system, i):
        try:
            return index_map[(id(system), i)]
        except KeyError:
            raise ValueError(
                f"Particle {i} is referenced by a force/virtual site but is not in "
                f"the atom list given for its segment, so it has no index in the "
                f"merged system."
            ) from None

    # Virtual sites (extra particles of 4-/5-point water, etc.). Set only
    # after ALL particles exist, since a site refers to other particles by
    # index. Their mass is already 0 (copied above), as OpenMM requires.
    n_virtual_sites = 0
    for system, indices in segments:
        for i in indices:
            if system.isVirtualSite(i):
                site = system.getVirtualSite(i)
                merged.setVirtualSite(
                    new_idx(system, i),
                    _remap_virtual_site(site, lambda j, s=system: new_idx(s, j)),
                )
                n_virtual_sites += 1

    for system, indices in segments:
        allowed = set(indices)

        for f in system.getForces():
            if isinstance(f, HarmonicBondForce):
                for i in range(f.getNumBonds()):
                    a1, a2, length, k = f.getBondParameters(i)
                    if a1 in allowed and a2 in allowed:
                        bond_force.addBond(new_idx(system, a1), new_idx(system, a2), length, k)

            elif isinstance(f, HarmonicAngleForce):
                for i in range(f.getNumAngles()):
                    a1, a2, a3, theta0, k = f.getAngleParameters(i)
                    if a1 in allowed and a2 in allowed and a3 in allowed:
                        angle_force.addAngle(
                            new_idx(system, a1), new_idx(system, a2), new_idx(system, a3), theta0, k
                        )

            elif isinstance(f, PeriodicTorsionForce):
                for i in range(f.getNumTorsions()):
                    a1, a2, a3, a4, periodicity, phase, k = f.getTorsionParameters(i)
                    if a1 in allowed and a2 in allowed and a3 in allowed and a4 in allowed:
                        torsion_force.addTorsion(
                            new_idx(system, a1), new_idx(system, a2),
                            new_idx(system, a3), new_idx(system, a4),
                            periodicity, phase, k,
                        )

            elif isinstance(f, NonbondedForce):
                for i in range(f.getNumExceptions()):
                    a1, a2, chargeprod, sigma, epsilon = f.getExceptionParameters(i)
                    if a1 in allowed and a2 in allowed:
                        nonbonded_force.addException(
                            new_idx(system, a1), new_idx(system, a2), chargeprod, sigma, epsilon
                        )

            elif isinstance(f, CMAPTorsionForce):
                # Copy this system's correction maps first; torsions refer to
                # maps by index, so shift them by however many maps the merged
                # force already holds from earlier systems.
                map_offset = cmap_force.getNumMaps()
                for m in range(f.getNumMaps()):
                    size, energy = f.getMapParameters(m)
                    cmap_force.addMap(size, energy)
                for t in range(f.getNumTorsions()):
                    map_index, *atoms8 = f.getTorsionParameters(t)
                    if all(a in allowed for a in atoms8):
                        cmap_force.addTorsion(
                            map_index + map_offset, *[new_idx(system, a) for a in atoms8]
                        )

            elif isinstance(f, CMMotionRemover):
                pass  # a single fresh CMMotionRemover is added to the merged system below

            else:
                raise NotImplementedError(
                    f"_merge_systems cannot transfer a {type(f).__name__}. Copying the "
                    f"other forces without it would silently change the force field. "
                    f"Add support for it here (see the CMAPTorsionForce case for the "
                    f"pattern) before using this force field."
                )

        for i in range(system.getNumConstraints()):
            a1, a2, dist = system.getConstraintParameters(i)
            if a1 in allowed and a2 in allowed:
                merged.addConstraint(new_idx(system, a1), new_idx(system, a2), dist)

    merged.addForce(bond_force)
    merged.addForce(angle_force)
    merged.addForce(torsion_force)
    merged.addForce(nonbonded_force)
    if cmap_force.getNumTorsions() > 0:
        merged.addForce(cmap_force)
    merged.addForce(CMMotionRemover())

    logger.info(
        f"Merged system: {merged.getNumParticles()} particles "
        f"({n_virtual_sites} virtual sites), "
        f"{cmap_force.getNumTorsions()} CMAP torsions, "
        f"{merged.getNumConstraints()} constraints"
    )
    return merged


def validate_system_consistency(omm_system, omm_topology, pdb_file):
    """Sanity check: particle counts must agree across System/Topology/saved PDB."""
    system_n_particles = omm_system.getNumParticles()
    topology_n_particles = omm_topology.getNumAtoms()

    warnings.filterwarnings("ignore", message=r"WARNING: duplicate atom", module="openmm")
    pdb = PDBFile(pdb_file)
    pdb_n_particles = pdb.topology.getNumAtoms()

    logger.info("System Consistency Check:")
    logger.info(f"Number of particles in OpenMM System: {system_n_particles}")
    logger.info(f"Number of particles in OpenMM Topology: {topology_n_particles}")
    logger.info(f"Number of particles in saved PDB: {pdb_n_particles}")

    if not (system_n_particles == topology_n_particles == pdb_n_particles):
        logger.error("Inconsistent number of particles found!")
        raise ValueError(
            "Inconsistent number of particles found!\n"
            f"OpenMM System: {system_n_particles}\n"
            f"OpenMM Topology: {topology_n_particles}\n"
            f"Saved PDB: {pdb_n_particles}\n"
        )

    logger.info("Particle count is consistent across all representations")
    return True


# --------------------------------------------------------------------------
# Ligand-only SMIRNOFF parameterization (fast: tens of atoms, one molecule)
# --------------------------------------------------------------------------

# Cache parsed SMIRNOFF ForceField objects by name. Building a ForceField
# re-parses the .offxml and (for older releases like openff-2.0.0.offxml)
# re-runs the internal "up-convert 0.3 -> 0.4" migration every time -- pure
# overhead if the same release is used for the ligand AND every cofactor,
# which is the common case. This does NOT speed up the actual chemical
# perception / parameter typing step (create_interchange) -- that scales
# with the molecule's own size/flexibility (rotatable bonds especially) and
# is the real, unavoidable cost for something as flexible as FAD.
_SMIRNOFF_FF_CACHE = {}


def _get_smirnoff_ff(smirnoff_ff_name: str) -> SMIRNOFFForceField:
    if smirnoff_ff_name not in _SMIRNOFF_FF_CACHE:
        logger.info(f"Loading SMIRNOFF force field (first use this run): {smirnoff_ff_name}")
        _SMIRNOFF_FF_CACHE[smirnoff_ff_name] = SMIRNOFFForceField(smirnoff_ff_name)
    return _SMIRNOFF_FF_CACHE[smirnoff_ff_name]


@time_tracker
def parameterize_ligand_smirnoff(ligand_mol: Molecule, smirnoff_ff_name: str):
    """
    Returns (ligand_system, interchange). The interchange is returned too so
    an export-quality System (real bond force constants even for bonds SMIRNOFF
    would otherwise constrain -- see `_export_system_from_interchange`) can be
    built later via a second, CHEAP `.to_openmm()` call on the SAME interchange
    object, without re-running the expensive chemical-perception/typing step
    (`create_interchange`) a second time.
    """
    logger.info(f"Parameterizing ligand with SMIRNOFF force field: {smirnoff_ff_name}")
    ff = _get_smirnoff_ff(smirnoff_ff_name)
    topology = ligand_mol.to_topology()
    interchange = ff.create_interchange(
        topology, 
        charge_from_molecules=[ligand_mol]
    )
    ligand_system = interchange.to_openmm()
    logger.info(f"Ligand parameterized: {ligand_system.getNumParticles()} atoms")

    return ligand_system, interchange


def _export_system_from_interchange(interchange) -> System:
    """
    Build a System from an already-computed Interchange, keeping REAL
    HarmonicBondForce parameters even for bonds that would otherwise be
    constraint-only (add_constrained_forces=True). Used only for the AMBER
    export path, where downstream tools (ParmEd) need literal bond force
    constants rather than a rigid Constraint with no parameters at all.
    Cheap: `create_interchange()` (the expensive typing step) already ran
    once; this just re-converts the same result differently.
    """
    return interchange.to_openmm(add_constrained_forces=True)


# --------------------------------------------------------------------------
# Protein + water + ions parameterization (fast: plain OpenMM ForceField)
# --------------------------------------------------------------------------


@time_tracker
def build_protein_water_system(
    modeller: Modeller, ff_protein: str, ff_water: str,
    constraints=HBonds, rigid_water: bool = True,
) -> System:
    logger.info(
        f"Parameterizing protein/water/ions with OpenMM ForceField "
        f"({ff_protein}, {ff_water}), constraints={constraints}, rigidWater={rigid_water}"
    )
    forcefield = OpenMMForceField(ff_protein, ff_water)
    # 4-/5-point water models need their extra particles (e.g. the M site)
    # present in the topology. They normally survive the solvated PDB, but if
    # any are missing this adds them; for 3-point water it does nothing.
    modeller.addExtraParticles(forcefield)
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=PME,
        nonbondedCutoff=1.0 * omm_unit.nanometer,
        constraints=constraints,
        rigidWater=rigid_water,
    )
    logger.info(f"Protein/water/ions parameterized: {system.getNumParticles()} atoms")
    return system


# --------------------------------------------------------------------------
# Main Function
# --------------------------------------------------------------------------


@time_tracker
def main(config, print_detailed_info=False):
    logger.info("========================================================")
    logger.info("Forcefield Parameterization (fast path: amber + SMIRNOFF-ligand-only)")
    logger.info("========================================================")

    need_export_system = bool(config.get("export_prmtop") or config.get("mmpbsa"))

    # --- Load ligand (if any) ---
    if config["path_ligand"] == "":
        ligand_mol = None
    else:
        ligand_mol = ligand_util.prepare_ligand_from_sdf(config["path_ligand"])

    # --- Load solvated protein+water+ions (no ligand) ---
    try:
        pdb = PDBFile(config["path_protein_solvated"])
    except Exception as e:
        logger.error(f"❌ Error loading solvated protein PDB: {e}")
        return
    modeller = Modeller(pdb.topology, pdb.positions)

    box_vectors = pdb.topology.getPeriodicBoxVectors()
    if box_vectors is None:
        logger.error(
            "No periodic box vectors found on the solvated PDB "
            f"({config['path_protein_solvated']}). Cannot build a PME system."
        )
        return

    # --- Load cofactors (e.g. FAD, FMN) from user-supplied SDFs ---
    # config["cofactor_sdfs"] = {"FAD": "/path/to/fad.sdf", ...} -- same dict
    # run_solvation.py used to know which residues to strip before solvation.
    # NOTE: cofactors use their OWN charge method (config["cofactor_charge_method"],
    # default "gasteiger"), NOT ligand_util's AM1-BCC -- AM1-BCC via sqm can be
    # impractically slow for a large cofactor like FAD (86 heavy+H atoms).
    # See cofactor_util.py docstring for details / how to use NAGL instead.
    cofactor_molecules = cofactor_util.load_cofactor_molecules(
        config.get("cofactor_sdfs", {}),
        charge_method=config.get("cofactor_charge_method", "gasteiger"),
    )
    if cofactor_molecules:
        logger.info(f"Loaded {len(cofactor_molecules)} cofactor(s) to re-add: {list(cofactor_molecules)}")

    omm_system_export = None  # only built if need_export_system

    if ligand_mol is None and not cofactor_molecules:
        # Nothing extra to add: just build protein+water system directly.
        omm_system = build_protein_water_system(
            modeller, config["ff_protein"], config["ff_water"]
        )
        omm_topology = modeller.topology
        final_positions = modeller.positions

        if need_export_system:
            # Real bond force constants for X-H bonds/rigid-water bonds+angles
            # too, instead of a placeholder -- see run_forcefield_parameterization
            # module docstring / amber_files.py for why this matters.
            omm_system_export = build_protein_water_system(
                modeller, config["ff_protein"], config["ff_water"],
                constraints=None, rigid_water=False,
            )
    else:
        # Collect every "occupant" (ligand + cofactors) whose position needs
        # protecting from solvent clashes, since they were all excluded from
        # the system during solvation.
        occupant_molecules = list(cofactor_molecules.values())
        if ligand_mol is not None:
            occupant_molecules.append(ligand_mol)

        all_occupant_positions_nm = []
        for mol in occupant_molecules:
            all_occupant_positions_nm.extend(_conformer_positions_nm(mol))

        protected_waters_path = config.get("path_protected_waters") or _protected_waters_sidecar_path(
            config.get("path_protein_solvated")
        )
        protected_residue_keys = load_protected_water_keys(protected_waters_path)

        radius_nm = (2.5 * omm_unit.angstrom).value_in_unit(omm_unit.nanometer)
        modeller = remove_clashing_solvent(
            modeller, all_occupant_positions_nm, radius_nm,
            protected_residue_keys=protected_residue_keys,
        )
        modeller = remove_self_clashing_waters(
            modeller, protected_residue_keys=protected_residue_keys,
        )

        # Protein+water+ion system (ligand/cofactors excluded, fast plain-OpenMM path)
        protein_water_system = build_protein_water_system(
            modeller, config["ff_protein"], config["ff_water"]
        )
        n_protein_water_atoms = modeller.topology.getNumAtoms()

        # Export-quality protein+water+ion system: built HERE, before any
        # modeller.add() calls below mutate `modeller` in place, while it
        # still represents exactly protein+water+ions (same atom count/order
        # as `protein_water_system` above -- only the force PARAMETERS
        # differ: real bond/angle terms instead of Constraints).
        protein_water_system_export = None
        if need_export_system:
            protein_water_system_export = build_protein_water_system(
                modeller, config["ff_protein"], config["ff_water"],
                constraints=None, rigid_water=False,
            )

        segments = [(protein_water_system, list(range(0, n_protein_water_atoms)))]
        segments_export = (
            [(protein_water_system_export, list(range(0, n_protein_water_atoms)))]
            if need_export_system else None
        )

        # Ligand-only system (fast, SMIRNOFF, scoped to just the ligand)
        if ligand_mol is not None:
            ligand_system, ligand_interchange = parameterize_ligand_smirnoff(
                ligand_mol, config["ff_small_molecule_openff"]
            )
            n_ligand_atoms = ligand_system.getNumParticles()
            modeller.add(_build_named_topology(ligand_mol, "LIG"), _conformer_positions_openmm(ligand_mol))
            _assign_unique_chain_id(modeller, list(modeller.topology.chains())[-1])
            segments.append((ligand_system, list(range(0, n_ligand_atoms))))
            if need_export_system:
                ligand_system_export = _export_system_from_interchange(ligand_interchange)
                segments_export.append((ligand_system_export, list(range(0, n_ligand_atoms))))

        # Each cofactor: its own SMIRNOFF system, appended the same way
        for name, mol in cofactor_molecules.items():
            cofactor_system, cofactor_interchange = parameterize_ligand_smirnoff(
                mol, config["ff_small_molecule_openff"]
            )
            n_cofactor_atoms = cofactor_system.getNumParticles()
            modeller.add(_build_named_topology(mol, "UNK"), _conformer_positions_openmm(mol))
            _assign_unique_chain_id(modeller, list(modeller.topology.chains())[-1])
            segments.append((cofactor_system, list(range(0, n_cofactor_atoms))))
            if need_export_system:
                cofactor_system_export = _export_system_from_interchange(cofactor_interchange)
                segments_export.append((cofactor_system_export, list(range(0, n_cofactor_atoms))))
            logger.info(f"Cofactor {name}: {n_cofactor_atoms} atoms parameterized and queued for merge")

        omm_system = _merge_systems(segments, box_vectors)
        omm_topology = modeller.topology
        final_positions = modeller.positions

        logger.info(
            f"Merged system: {omm_system.getNumParticles()} total atoms across "
            f"{len(segments)} segment(s) (protein/water/ion + ligand + cofactors)"
        )

        if need_export_system:
            omm_system_export = _merge_systems(segments_export, box_vectors)
            logger.info(
                f"Merged EXPORT system (real bond params, no constraints): "
                f"{omm_system_export.getNumParticles()} total atoms"
            )

    # --- Save outputs (same file paths/names as before) ---
    logger.info("Creating OpenMM System and Topology Files...")

    # Final safety net before writing anything: guarantee no two atoms in
    # the ENTIRE topology share a (chain, residue, atom name) triple --
    # see _deduplicate_pdb_ids for exactly why this matters with
    # keepIds=True. Applies regardless of which path above built
    # omm_topology (fast protein+water-only path, or the full path with
    # ligand/cofactors).
    _deduplicate_pdb_ids(omm_topology)

    try:
        with open(config["path_openff_interchange"], "w") as f:
            # keepIds=True -- see run_solvation.py's PDBFile.writeFile() call
            # for the full explanation. Without it, OpenMM's default PDB
            # writer discards the Topology's real chain/residue IDs (which
            # trace all the way back to the original input PDB via
            # Modeller.add() only ever APPENDING the ligand/cofactor
            # residues here, never touching the protein's existing ones)
            # and renumbers everything sequentially from 1 instead.
            PDBFile.writeFile(omm_topology, final_positions, f, keepIds=True)

        with open(config["path_openmm_topology"], "wb") as f:
            pickle.dump(omm_topology, f)

        with open(config["path_openmm_system"], "w") as xml_file:
            xml_file.write(XmlSerializer.serialize(omm_system))

        if omm_system_export is not None:
            with open(config["path_openmm_system_amber_export"], "w") as xml_file:
                xml_file.write(XmlSerializer.serialize(omm_system_export))
            logger.info(
                f"OpenMM export System (real bond params, for AMBER/MMPBSA): "
                f"{config['path_openmm_system_amber_export']}"
            )

        validate_system_consistency(
            omm_system, omm_topology, config["path_openff_interchange"]
        )
        logger.info("OpenMM System and Topology Files created successfully")
        logger.info(f"Structure PDB: {config['path_openff_interchange']}")
        logger.info(f"OpenMM Topology: {config['path_openmm_topology']}")
        logger.info(f"OpenMM System: {config['path_openmm_system']}")
    except Exception as e:
        logger.error(f"Error creating OpenMM System and Topology Files: {e}")
        raise e


if __name__ == "__main__":
    main()
