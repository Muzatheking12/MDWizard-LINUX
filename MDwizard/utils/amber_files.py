"""
AMBER file utilities for molecular dynamics simulations.

This module provides functions for converting the simulated system to AMBER
format, validating AMBER topology files, and handling residue counting and
molecule detection in AMBER structures.

*** MODIFIED: offtopology_to_prmtop() no longer depends on
    path_openff_topology (an OpenFF Topology JSON) ***

WHY THIS CHANGED:
    The original implementation loaded a single OpenFF `Topology` (protein +
    water + ligand all together) from `config["path_openff_topology"]`,
    re-parameterized the WHOLE thing via SMIRNOFF
    (`ForceField(ff_small_molecule_openff, ff_protein_openff).create_interchange(...)`),
    and built the AMBER structure from that.

    The forcefield-parameterization step no longer builds that combined
    OpenFF Topology at all (protein/water is parameterized directly with a
    plain OpenMM `ForceField`, in AMBER's own format, for speed -- SMIRNOFF
    chemical perception over a full solvated protein is extremely slow; see
    run_forcefield_parameterization.py). So `path_openff_topology` is never
    written anymore, and the old code path here would always fail with
    FileNotFoundError.

    Instead, this now loads the already-fully-parameterized, already-merged
    OpenMM `System` + `Topology` that run_forcefield_parameterization.py
    saves to `path_openmm_system` (XML) and `path_openmm_topology` (pickle)
    -- exactly the same objects used to actually run the simulation, so
    this is guaranteed consistent with what was simulated, and there is no
    second SMIRNOFF-parameterization pass to pay for. This mirrors exactly
    what the original code passed into `parmed.openmm.load_topology()`
    (topology + system, no positions), just sourced differently.
"""

import os
import pickle
from typing import List, Set

import parmed
from openmm import XmlSerializer, HarmonicBondForce, unit as omm_unit

from MDwizard.utils import info_logger
import logging

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------------------

WATER_RESIDUES = ["WAT", "HOH"]
# "UNL" added: OpenFF Toolkit's default residue name when converting a
# Molecule (e.g. the docking ligand, loaded from a plain SDF with no
# explicit residue metadata) to an OpenMM Topology, via
# `Molecule.to_topology().to_openmm()`. This is what the ligand residue is
# actually named at THIS point in the pipeline (before any later renaming
# step, e.g. clean_pdb_connect.remove_pdb_conect_and_rename_chain, which
# runs on the post-minimization PDB -- after this prmtop is built). Verify
# against your own logs (or `unique_residues` logged by validate_prmtop
# below) and add your actual residue name here if it differs.
LIGAND_RESIDUES = ["LIG", "UNL", "UNK"]
ION_RESIDUES = {"NA": "sodium", "CL": "chloride"}


# ------------------------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------------------------


def _count_residues_by_type(amber_structure: parmed.Structure) -> dict:
    residue_counts = {}

    # Count water molecules
    water_residues = [
        res for res in amber_structure.residues if res.name in WATER_RESIDUES
    ]
    residue_counts["water"] = len(water_residues)

    # Count ions
    for ion_code, ion_name in ION_RESIDUES.items():
        ions = [res for res in amber_structure.residues if res.name == ion_code]
        residue_counts[ion_name] = len(ions)

    # Count ligands
    ligand_residues = [
        res for res in amber_structure.residues if res.name in LIGAND_RESIDUES
    ]
    residue_counts["ligand"] = len(ligand_residues)

    logger.info(f"Residue counts: {residue_counts}")

    return residue_counts


def _find_molecules(amber_structure: parmed.Structure) -> List[Set]:
    """Find separate molecules in the AMBER structure."""
    molecules = []
    remaining_atoms = set(amber_structure.atoms)

    while remaining_atoms:
        start_atom = remaining_atoms.pop()
        current_molecule = {start_atom}
        to_process = {start_atom}

        while to_process:
            atom = to_process.pop()
            for bonded_atom in atom.bond_partners:
                if bonded_atom in remaining_atoms:
                    current_molecule.add(bonded_atom)
                    to_process.add(bonded_atom)
                    remaining_atoms.remove(bonded_atom)

        molecules.append(current_molecule)
    logger.info(f"Number of seperate molecules: {len(molecules)}")

    return molecules


def _check_problematic_bonds(amber_structure: parmed.Structure) -> List[str]:
    """Check for bonds with missing type information."""
    problematic_bonds = []

    for bond in amber_structure.bonds:
        if bond.type is None:
            atom1_info = (
                f"{bond.atom1.residue.name} "
                f"{bond.atom1.residue.idx + 1} "
                f"{bond.atom1.name}"
            )
            atom2_info = (
                f"{bond.atom2.residue.name} "
                f"{bond.atom2.residue.idx + 1} "
                f"{bond.atom2.name}"
            )
            problematic_bonds.append(f"Bond between {atom1_info} and {atom2_info}")

    logger.info(f"Problematic bonds: {problematic_bonds}")
    return problematic_bonds


def validate_prmtop(config) -> None:
    logger.info("Validating AMBER topology file...")
    amber_structure = parmed.load_file(config["path_amber_solvated"])

    # Check unique residues
    unique_residues = set(residue.name for residue in amber_structure.residues)
    logger.info(f"Residues in AMBER structure: {unique_residues}")

    # Count different types of residues
    residue_counts = _count_residues_by_type(amber_structure)
    logger.info(f"Number of water molecules: {residue_counts['water']}")
    logger.info(f"Number of sodium ions: {residue_counts['sodium']}")
    logger.info(f"Number of chloride ions: {residue_counts['chloride']}")
    logger.info(f"Number of ligands: {residue_counts['ligand']}")

    # Check for multiple molecules
    logger.info("Checking for multiple molecules:")
    molecules = _find_molecules(amber_structure)
    logger.info(f"Found {len(molecules)} separate molecules")

    # Check bonds with missing type information
    problematic_bonds = _check_problematic_bonds(amber_structure)

    if problematic_bonds:
        logger.warning("⚠️ Warning: Found bonds with missing type information:")
        for bond in problematic_bonds:
            logger.warning(f"  - {bond}")
        logger.warning("This might indicate:")
        logger.warning("1. Missing force field parameters")
        logger.warning("2. Incompatible force field types")
        logger.warning("3. Issues with ligand parameters")
        raise ValueError(
            "Cannot create Amber topology due to missing bond type information"
        )

    logger.info("Successfully validated AMBER topology file")


# ------------------------------------------------------------------------------
# Conversion Functions
# ------------------------------------------------------------------------------


def load_omm_system_and_topology(config):
    """
    Load the OpenMM System + Topology to convert to AMBER format.

    Prefers `path_openmm_system_amber_export` -- a System built with real
    bond force constants even for bonds that would otherwise be
    constraint-only (built by run_forcefield_parameterization.py only when
    config["export_prmtop"] or config["mmpbsa"] is True). Falls back to the
    regular (simulation) `path_openmm_system` if the export variant wasn't
    built, e.g. because you're running an older version of
    run_forcefield_parameterization.py, or export_prmtop/mmpbsa was enabled
    only after that step already ran -- in that fallback case,
    `_add_missing_bond_params_for_constraints` below still protects against
    the ParmEd crash, just with placeholder (not literal) force constants
    for constrained bonds.
    """
    with open(config["path_openmm_topology"], "rb") as f:
        omm_topology = pickle.load(f)

    export_path = config.get("path_openmm_system_amber_export")
    if export_path and os.path.exists(export_path):
        logger.info(f"Using export-quality System (real bond params): {export_path}")
        system_path = export_path
    else:
        logger.warning(
            "No export-quality System found (path_openmm_system_amber_export); "
            "falling back to the simulation System. Constrained bonds (e.g. X-H) "
            "will get PLACEHOLDER force constants, not literal force-field values -- "
            "see _add_missing_bond_params_for_constraints below. Re-run "
            "forcefield parameterization with export_prmtop/mmpbsa enabled to "
            "get literal values instead."
        )
        system_path = config["path_openmm_system"]

    with open(system_path, "r") as f:
        omm_system = XmlSerializer.deserialize(f.read())

    return omm_system, omm_topology


# Generic placeholder bond force constant for constrained (SHAKE/RATTLE'd)
# bonds that have no HarmonicBondForce entry at all in the source System.
# This is the normal, expected state for every X-H bond whenever the System
# was built with constraints=HBonds (as run_forcefield_parameterization.py
# does): OpenMM fully discards the force constant for those bonds, keeping
# ONLY a rigid distance Constraint. Since such a bond is held perfectly
# rigid regardless of what k is, writing a nominal placeholder here is
# standard practice for AMBER export of constrained systems -- PROVIDED
# whatever consumes this prmtop also applies a constraint algorithm to
# these same bonds (e.g. ntc=2/ntf=2 in sander/pmemd, or constraints=HBonds
# again if re-imported into OpenMM). If you need literal, physically
# accurate force constants instead (e.g. for normal-mode analysis), rebuild
# the System with constraints disabled before export rather than relying on
# this placeholder.
_PLACEHOLDER_CONSTRAINED_BOND_K = 340.0 * omm_unit.kilocalorie_per_mole / omm_unit.angstrom**2


def _add_missing_bond_params_for_constraints(omm_system) -> int:
    """
    For every OpenMM Constraint whose atom pair has NO corresponding
    HarmonicBondForce entry, add one using the constraint's own EXACT
    equilibrium distance and a nominal placeholder force constant.

    Without this, ParmEd's AmberParm.from_structure() crashes with:
        AttributeError: 'NoneType' object has no attribute 'used'
    while trying to write AMBER's BOND_FORCE_CONSTANT/BOND_EQUIL_VALUE
    records for a bond that has no parameters at all (bond.type is None).

    Returns the number of bonds patched, for logging.
    """
    bond_force = None
    for f in omm_system.getForces():
        if isinstance(f, HarmonicBondForce):
            bond_force = f
            break
    if bond_force is None:
        bond_force = HarmonicBondForce()
        omm_system.addForce(bond_force)

    existing_pairs = set()
    for i in range(bond_force.getNumBonds()):
        a1, a2, _, _ = bond_force.getBondParameters(i)
        existing_pairs.add(frozenset((a1, a2)))

    n_added = 0
    for i in range(omm_system.getNumConstraints()):
        a1, a2, distance = omm_system.getConstraintParameters(i)
        if frozenset((a1, a2)) not in existing_pairs:
            bond_force.addBond(a1, a2, distance, _PLACEHOLDER_CONSTRAINED_BOND_K)
            existing_pairs.add(frozenset((a1, a2)))
            n_added += 1

    if n_added:
        logger.warning(
            f"{n_added} constrained bond(s) (e.g. X-H bonds under constraints=HBonds) had no "
            f"HarmonicBondForce parameters. Added placeholder bond force constants "
            f"({_PLACEHOLDER_CONSTRAINED_BOND_K}) using each bond's EXACT constraint distance "
            f"as the equilibrium length. This is standard practice for AMBER export of "
            f"constrained systems -- these bonds are held rigid by SHAKE/RATTLE regardless of "
            f"k, PROVIDED your downstream use of this prmtop also applies a constraint "
            f"algorithm to them (e.g. ntc=2 in sander/pmemd, or constraints=HBonds if "
            f"re-imported into OpenMM). If you need literal physical force constants for "
            f"these bonds instead (e.g. for normal-mode analysis), rebuild the System with "
            f"constraints disabled in run_forcefield_parameterization.py before export."
        )
    return n_added


def offtopology_to_prmtop(config) -> None:
    logger.info("Converting OpenMM System/Topology to AMBER topology...")

    omm_system, omm_topology = load_omm_system_and_topology(config)

    # Sanity check: was a ligand actually configured for this run? (Replaces
    # the old atom-count heuristic over OpenFF Topology.molecules, which no
    # longer exists here -- config["path_ligand"] is the authoritative,
    # already-used-elsewhere-in-the-pipeline source of truth for this.)
    if config.get("path_ligand"):
        logger.info(f"Ligand configured for this system: {config['path_ligand']}")
    else:
        logger.info("No ligand configured for this system (protein/water/cofactors only)")

    # Patch in placeholder parameters for constrained bonds (see docstring
    # above) -- required for ParmEd to write a valid AMBER bond section.
    _add_missing_bond_params_for_constraints(omm_system)

    # Create ParmEd structure and save
    parmed_structure = parmed.openmm.load_topology(omm_topology, omm_system)
    parmed_structure.save(str(config["path_amber_solvated"]), overwrite=True)

    logger.info(
        f"Successfully converted OpenMM System/Topology to AMBER topology: {config['path_amber_solvated']}"
    )


def export_prmtop(config):
    """Export the AMBER topology to a PRM topology file."""
    # Convert the merged OpenMM System/Topology to AMBER topology
    offtopology_to_prmtop(config)
    validate_prmtop(config)
