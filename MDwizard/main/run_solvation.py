"""
This script loads a PDB file, calculates the bounding box dimensions, and solvates the system using OpenMM.

*** MODIFIED to fix "No template found for residue ... (FAD)" errors ***

WHY THIS FAILED BEFORE:
    `Modeller.addSolvent(forcefield, ...)` internally calls
    `forcefield.createSystem(self.topology, ...)` on the FULL topology
    (see the traceback: modeller.py calls forcefield.createSystem inside
    addSolvent). That means EVERY residue already in the topology needs a
    template in the ForceField you pass in -- not just water/ions. A bound
    cofactor like FAD (not a standard amino acid, water, or ion) has no
    template in amber14-all.xml, so this failed.

WHAT CHANGED:
    Before computing the bounding box / calling addSolvent, any residue
    whose name matches a key in `config["cofactor_sdfs"]` (e.g. "FAD",
    "FMN") is simply deleted from the modeller. You provide your own
    correctly-bonded SDF for each such cofactor -- see cofactor_util.py --
    so there's nothing to extract/reconstruct here; this step just needs
    to know which residue NAMES to keep out of the solvation step's
    ForceField. Solvation then proceeds exactly as before on the
    cofactor-free system. The cofactor is re-added (with its own SMIRNOFF
    parameters, loaded from the SDF you provided) in the
    forcefield-parameterization step, the same way the docking ligand is
    handled.

### Overview:
1. **Load PDB file**: Reads the protein structure from a PDB file.
2. **Remove cofactors**: Deletes any residues matching config["cofactor_sdfs"] keys.
3. **Compute bounding box**: Determines the dimensions of the (cofactor-free) protein.
4. **Define simulation box**: Adds a buffer and builds box vectors for the
   requested periodic box shape.
5. **Add solvent**: Uses OpenMM's `Modeller` to solvate the (cofactor-free) system.
6. **Save solvated structure**: Outputs the solvated system to a PDB file.

### Periodic box shapes (`config["solv_box_shape"]`):
- `"cubic"`: a single box length (largest bounding-box dimension + buffer)
  used on all three axes -- the box is a perfect cube.
- `"orthorhombic"` (default): independent x/y/z lengths, each the
  bounding-box dimension along that axis plus the buffer -- a rectangular
  box, tighter-fitting than cubic for non-globular solutes.
- `"truncated_octahedron"` / `"rhombic_dodecahedron"`: space-filling
  triclinic shapes that waste far less water than a cubic/orthorhombic
  box around a roughly globular solute (~29% and ~25% less volume than
  the equivalent cube, respectively). Built via OpenMM's own native
  `boxShape` + `padding` mechanism in `Modeller.addSolvent` rather than by
  hand, since OpenMM already knows how to construct the minimal-volume
  triclinic lattice of these shapes.
- `"triclinic"`: a fully general triclinic box built from the (buffered)
  bounding-box edge lengths plus user-supplied crystallographic angles
  (`config["solv_triclinic_alpha/beta/gamma"]`, degrees). Angles of
  90/90/90 reduce this to the orthorhombic case.

### Parameters:
- `PDB_FILE`: Path to the input PDB file.
- `SOLVATED_FILE`: Path to save the solvated PDB file.
- `BUFFER`: Extra space added to the bounding box for solvation (default: 2.5 nm).
- `IONIC_STRENGTH`: The ionic concentration for solvation (default: 0.15 M).
- `FORCEFIELD_FILES`: Force field files used for modeling the system.
- `cofactor_sdfs` (new, optional): dict mapping residue name -> path to a
  correctly-bonded SDF for that cofactor, e.g.
  {"FAD": "/path/to/fad.sdf", "FMN": "/path/to/fmn.sdf"}. Residues whose
  name matches a key here are removed before solvation and re-added (with
  SMIRNOFF parameters loaded from the given SDF) in
  run_forcefield_parameterization.py. This is the SAME config key that
  step reads, so both stay in sync automatically.

### Usage:
Run the script:
```bash
python script.py
"""

# Standard library imports
import json
import os

import numpy as np

# Third-party imports
from openmm.app import PDBFile, Modeller, ForceField
from openmm import Vec3
from openmm.unit import nanometer as nm, molar
from pdbfixer import PDBFixer

# Custom imports & logging
from MDwizard.utils.fileparser import time_tracker
from MDwizard.utils import info_logger
from MDwizard.utils.chain_capping import plan_and_apply_auto_caps
import logging


logger = logging.getLogger(__name__)


def _reduce_triclinic_vectors(a, b, c):
    """
    Reduce a set of triclinic box vectors into the canonical form OpenMM
    requires, using the exact procedure given in the OpenMM user guide for
    constructing periodic box vectors:

        c -= b * round(c[1] / b[1])
        c -= a * round(c[0] / a[0])
        b -= a * round(b[0] / a[0])

    OpenMM requires periodic box vectors of the form:
        a = (ax,  0,  0)
        b = (bx, by,  0)
        c = (cx, cy, cz)
    with ax, by, cz > 0. Vectors built directly from crystallographic edge
    lengths + angles (see `_triclinic_vectors_from_lengths_angles` below)
    already have this lower-triangular shape, but OpenMM additionally
    requires the box be as close to "cubic" as possible -- i.e. |bx| <=
    ax/2, |cx| <= ax/2, |cy| <= by/2 -- or `addSolvent`/`Context` creation
    will raise. This function fixes that up without changing the box's
    volume or shape, only which (equivalent) lattice vectors describe it.
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    c = c - b * round(c[1] / b[1])
    c = c - a * round(c[0] / a[0])
    b = b - a * round(b[0] / a[0])

    return a, b, c


def _triclinic_vectors_from_lengths_angles(a_len, b_len, c_len, alpha_deg, beta_deg, gamma_deg):
    """
    Build a set of triclinic box vectors (nanometers) from the standard
    crystallographic edge lengths `a_len, b_len, c_len` and angles
    `alpha_deg` (angle between b & c), `beta_deg` (angle between a & c),
    `gamma_deg` (angle between a & b), using the standard
    crystallographic-to-Cartesian construction:

        a = (a_len, 0, 0)
        b = (b_len*cos(gamma), b_len*sin(gamma), 0)
        c = (c_len*cos(beta), c_len*(cos(alpha) - cos(beta)*cos(gamma))/sin(gamma), cz)

    where cz is whatever value makes |c| == c_len. alpha=beta=gamma=90 (the
    default) collapses this to an ordinary rectangular box.

    The raw vectors from this construction already have OpenMM's required
    lower-triangular shape, but are not necessarily minimal, so they're
    passed through `_reduce_triclinic_vectors` before being returned.
    """
    alpha = np.radians(alpha_deg)
    beta = np.radians(beta_deg)
    gamma = np.radians(gamma_deg)

    ax = a_len
    bx = b_len * np.cos(gamma)
    by = b_len * np.sin(gamma)
    cx = c_len * np.cos(beta)
    cy = c_len * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    cz_sq = c_len ** 2 - cx ** 2 - cy ** 2

    if cz_sq <= 0:
        raise ValueError(
            f"Triclinic angles (alpha={alpha_deg}, beta={beta_deg}, "
            f"gamma={gamma_deg}) are not geometrically valid for edge "
            f"lengths a={a_len}, b={b_len}, c={c_len} -- they would "
            f"require an imaginary c[z] component. Choose angles closer "
            f"to 90 degrees, or larger edge lengths (bigger box_buffer)."
        )
    cz = np.sqrt(cz_sq)

    a_vec = np.array([ax, 0.0, 0.0])
    b_vec = np.array([bx, by, 0.0])
    c_vec = np.array([cx, cy, cz])

    return _reduce_triclinic_vectors(a_vec, b_vec, c_vec)


def _deduplicate_pdb_ids(topology):
    """
    Walk the ENTIRE topology (every chain, in order) and guarantee every
    atom ends up with a unique (chain.id, residue.id, atom.name) triple --
    the exact combination OpenMM's own PDB reader uses to decide two atom
    records are "the same atom" and silently merge/drop the surplus on
    re-read.

    WHY THIS IS NEEDED HERE SPECIFICALLY: this is the FIRST place a water
    chain (just added by addSolvent(), a few lines below) exists
    alongside the protein's own chain(s) in the same topology. addSolvent()
    has no visibility into what chain ID / residue numbers the protein
    already used -- so if any water residue's (chain, resid) happens to
    coincide with a pre-existing protein residue's (chain, resid), their
    atoms can collide by NAME too (a water oxygen is literally named "O",
    the same name every protein backbone residue uses for its carbonyl
    oxygen). With keepIds=True on the writeFile() call below (needed so
    the protein's real numbering survives at all -- see that call's own
    comment), nothing else prevents this collision from reaching the
    written file, where it then causes OpenMM's own reader to silently
    drop the surplus atom on any later re-read (e.g. the consistency
    check in run_forcefield_parameterization.py, or simply whatever loads
    this file next).

    Atoms are iterated in the topology's own existing order -- the
    PROTEIN's chains were built first (by PDBFixer, before addSolvent()
    ever runs), so whichever residue is encountered FIRST for a given
    (chain.id, residue.id) always keeps its id completely untouched.
    Only a LATER residue (i.e. water/ion) that collides with something
    already seen gets bumped to a fresh, guaranteed-unique residue id
    within its OWN chain.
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
            f"(chain, residue, atom name) collisions between newly-added solvent/ions "
            f"and the protein's existing numbering (protein numbering itself is never "
            f"touched by this)."
        )
    return n_renumbered


# Kept in sync with run_forcefield_parameterization.py's own WATER_RESNAMES
# (that file has the authoritative comment on why each name is here).
WATER_RESNAMES = {"HOH", "WAT", "TIP3", "TIP4", "TIP5", "SOL", "SPC"}


def _protected_waters_sidecar_path(path_protein_solvated):
    """
    Derive where the "protected waters" sidecar JSON lives, given the
    solvated-PDB output path. run_forcefield_parameterization.py derives
    the SAME path from config["path_protein_solvated"] to read this back --
    see that file's copy of this function. Override by setting
    config["path_protected_waters"] explicitly in both places if you'd
    rather not rely on the derived default.
    """
    base, _ext = os.path.splitext(path_protein_solvated)
    return base + ".protected_waters.json"


def _snapshot_protected_waters(topology):
    """
    Record (chain.id, residue.id) for every water residue ALREADY present
    in `topology` at this point -- i.e. BEFORE addSolvent() is called a few
    lines below main(). These are the crystallographic/original waters
    carried through from the input PDB (complex.pdb, after prep.py's
    split_complex), as distinct from the thousands of filler TIP3P waters
    addSolvent() is about to add on top of them.

    WHY THIS HAS TO HAPPEN HERE, BEFORE addSolvent(): once addSolvent()
    runs, original and bulk-added waters are indistinguishable by anything
    in the topology itself -- same residue name ("HOH"), and nothing else
    marks one as "the important one from the crystal structure" vs. "just
    filler". Capturing the list now, before that happens, is the only
    point in the pipeline where the distinction still exists.

    Per `_deduplicate_pdb_ids`'s own invariant (residues encountered FIRST
    keep their id; only a LATER-colliding residue is renumbered), these
    residues are always encountered before anything addSolvent() adds, so
    their (chain.id, residue.id) here will still be valid after dedup runs
    later in this same function -- nothing needs to be re-mapped.
    """
    return [
        {"chain_id": residue.chain.id, "residue_id": residue.id}
        for residue in topology.residues()
        if residue.name in WATER_RESNAMES
    ]


def _write_protected_waters(protected, path):
    with open(path, "w") as f:
        json.dump(protected, f, indent=2)
    logger.info(
        f"Recorded {len(protected)} pre-existing (crystallographic) water "
        f"residue(s) as protected from later clash-removal -> {path}"
    )


def _remove_cofactor_residues(modeller: Modeller, resnames):
    """
    Delete any residues in `modeller` whose name is in `resnames`.
    Returns the number of residues removed (for logging).
    """
    if not resnames:
        return 0

    target_residues = [
        res for res in modeller.topology.residues() if res.name in resnames
    ]
    if not target_residues:
        return 0

    atoms_to_delete = [atom for res in target_residues for atom in res.atoms()]
    modeller.delete(atoms_to_delete)
    logger.info(
        f"Removed {len(target_residues)} cofactor residue(s) "
        f"({len(atoms_to_delete)} atoms) prior to solvation: "
        f"{[res.name for res in target_residues]}"
    )
    return len(target_residues)


@time_tracker
def add_water(config):
    logger.info("========================================================")
    logger.info("SOLVATION")
    logger.info("========================================================")

    logger.info("Loading PDB file & adding missing hydrogens...")
    fixer = PDBFixer(filename=config.get("path_protein"))
    fixer.findMissingResidues()
    apply_caps = plan_and_apply_auto_caps(
        fixer, max_residues_to_fill=config.get("max_residues_to_fill", 3), logger=logger
    )

    fixer.findMissingAtoms()
    n_missing_heavy = sum(len(v) for v in fixer.missingAtoms.values())
    if n_missing_heavy > 0:
        logger.info(f"Found {n_missing_heavy} missing heavy atom(s) (including any real gaps to fill)")
    else:
        logger.info("No missing heavy atoms found")

    try:
        fixer.addMissingAtoms()
    except Exception as e:
        logger.exception(f"PDBFixer failed: {e}")
        raise

    apply_caps(fixer)

    logger.info("Adding missing hydrogens...")
    fixer.addMissingHydrogens(pH=config.get("solv_pH"))

    # Create Modeller instance from fixed structure
    modeller = Modeller(fixer.topology, fixer.positions)

    # --- Remove cofactor residues (e.g. FAD, FMN) so addSolvent's internal
    #     forcefield.createSystem() never has to parameterize them. You
    #     provide correctly-bonded SDFs for these via config["cofactor_sdfs"];
    #     they're re-added + parameterized in run_forcefield_parameterization.py ---
    cofactor_resnames = list(config.get("cofactor_sdfs", {}).keys())
    _remove_cofactor_residues(modeller, cofactor_resnames)

    # Snapshot which HOH residues are the ORIGINAL/crystallographic waters
    # -- taken now, before addSolvent() below adds bulk solvent, since
    # that's the last point they're distinguishable from filler water at
    # all. Written out after solvation (once dedup has run) so
    # run_forcefield_parameterization.py's clash-removal step can protect
    # these specific residues instead of treating every "HOH" the same way.
    protected_waters = _snapshot_protected_waters(modeller.topology)

    # Extract positions and convert to numpy array
    positions = np.array(
        [[atom.x, atom.y, atom.z] for atom in modeller.positions.value_in_unit(nm)]
    )

    # Calculate the min and max along each axis
    min_coords = np.min(positions, axis=0)
    max_coords = np.max(positions, axis=0)
    box_dimensions = max_coords - min_coords

    # Get forcefield from config
    forcefield = ForceField(config.get("ff_protein"), config.get("ff_water"))

    buffer_nm = config.get("solv_box_buffer")
    box_shape = config.get("solv_box_shape", "orthorhombic").strip().lower()
    logger.info(f"Periodic box shape requested: '{box_shape}'")

    common_solvent_kwargs = dict(
        ionicStrength=config.get("solv_ionic_strength") * molar,
        positiveIon=config.get("solv_positive_ion"),
        negativeIon=config.get("solv_negative_ion"),
        model=config.get("solv_model", "tip3p"),
    )

    if box_shape in ("cubic", "orthorhombic"):
        # Rectangular boxes: either all three axes forced to the same
        # length (cubic) or each axis padded independently (orthorhombic,
        # tighter-fitting for non-globular solutes).
        if box_shape == "cubic":
            side = float(np.max(box_dimensions)) + buffer_nm
            x_dimension = y_dimension = z_dimension = side
        else:
            x_dimension = box_dimensions[0] + buffer_nm
            y_dimension = box_dimensions[1] + buffer_nm
            z_dimension = box_dimensions[2] + buffer_nm

        logger.info("Water Box Dimensions (nanometers):")
        logger.info(f"Width (X-axis): {x_dimension}")
        logger.info(f"Height (Y-axis): {y_dimension}")
        logger.info(f"Depth (Z-axis): {z_dimension}")

        box_vecs = (
            Vec3(x_dimension, 0, 0) * nm,
            Vec3(0, y_dimension, 0) * nm,
            Vec3(0, 0, z_dimension) * nm,
        )

        logger.info("Adding Water and IONS.........")
        try:
            modeller.addSolvent(forcefield, boxVectors=box_vecs, **common_solvent_kwargs)
        except Exception as e:
            logger.error(f"Error adding solvent: {e}")
            raise

    elif box_shape in ("truncated_octahedron", "rhombic_dodecahedron"):
        # These are space-filling triclinic shapes whose faces aren't
        # axis-aligned, so hand-building their box vectors from a simple
        # bounding box + buffer (as done for cubic/orthorhombic above)
        # isn't viable. OpenMM's own `Modeller.addSolvent` already knows
        # how to construct the minimal-volume triclinic lattice of these
        # shapes directly from `boxShape` + `padding` (it computes the
        # solute's max diameter internally and builds the tightest lattice
        # of that shape that keeps every atom >= padding from every face),
        # so that native mechanism is used as-is here instead of boxVectors.
        openmm_shape = "octahedron" if box_shape == "truncated_octahedron" else "dodecahedron"
        logger.info(
            f"Using OpenMM's native '{openmm_shape}' box construction with "
            f"padding={buffer_nm} nm"
        )
        try:
            modeller.addSolvent(
                forcefield,
                boxShape=openmm_shape,
                padding=buffer_nm * nm,
                **common_solvent_kwargs,
            )
        except Exception as e:
            logger.error(f"Error adding solvent: {e}")
            raise

    elif box_shape == "triclinic":
        # Fully general triclinic box: edge lengths come from the buffered
        # bounding box (same as orthorhombic), but the box is skewed by
        # user-specified crystallographic angles instead of being forced
        # to 90/90/90.
        alpha = config.get("solv_triclinic_alpha", 90.0)
        beta = config.get("solv_triclinic_beta", 90.0)
        gamma = config.get("solv_triclinic_gamma", 90.0)

        a_len = box_dimensions[0] + buffer_nm
        b_len = box_dimensions[1] + buffer_nm
        c_len = box_dimensions[2] + buffer_nm

        a_vec, b_vec, c_vec = _triclinic_vectors_from_lengths_angles(
            a_len, b_len, c_len, alpha, beta, gamma
        )

        logger.info("Triclinic Box Vectors (nanometers):")
        logger.info(f"a: {a_vec}")
        logger.info(f"b: {b_vec}")
        logger.info(f"c: {c_vec}")
        logger.info(f"Angles (degrees): alpha={alpha}, beta={beta}, gamma={gamma}")

        box_vecs = (
            Vec3(*a_vec) * nm,
            Vec3(*b_vec) * nm,
            Vec3(*c_vec) * nm,
        )

        logger.info("Adding Water and IONS.........")
        try:
            modeller.addSolvent(forcefield, boxVectors=box_vecs, **common_solvent_kwargs)
        except Exception as e:
            logger.error(f"Error adding solvent: {e}")
            raise

    else:
        raise ValueError(
            f"Unknown solv_box_shape '{box_shape}'. Allowed values: "
            f"'cubic', 'orthorhombic', 'truncated_octahedron', "
            f"'rhombic_dodecahedron', 'triclinic'."
        )

    # Final safety net before writing: guarantee no two atoms in the
    # topology share a (chain, residue, atom name) triple -- see
    # _deduplicate_pdb_ids for why this matters now that keepIds=True is
    # used below (addSolvent() just added water/ion residues that have no
    # awareness of the protein's existing numbering).
    _deduplicate_pdb_ids(modeller.topology)

    protected_waters_path = config.get("path_protected_waters") or _protected_waters_sidecar_path(
        config.get("path_protein_solvated")
    )
    _write_protected_waters(protected_waters, protected_waters_path)

    with open(config.get("path_protein_solvated"), "w") as file:
        # keepIds=True: WITHOUT this, OpenMM's PDB writer discards whatever
        # chain/residue IDs are actually on the Topology and renumbers
        # everything sequentially from 1 (its default, keepIds=False) --
        # silently throwing away the original PDB's residue numbering even
        # though nothing else here ever touched it. This is the first of
        # several PDBFile.writeFile() calls across the pipeline (also in
        # run_forcefield_parameterization.py and run_energy_minimization.py)
        # that all need this same fix for numbering to survive end-to-end.
        PDBFile.writeFile(modeller.topology, modeller.positions, file, keepIds=True)
    logger.info(
        f"Saved solvated structure to: {config.get('path_protein_solvated')}"
    )


if __name__ == "__main__":
    add_water()
