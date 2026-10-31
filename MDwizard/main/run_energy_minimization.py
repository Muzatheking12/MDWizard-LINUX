"""
This script performs energy minimization and equilibration of a molecular system using OpenMM.
It loads a pre-prepared system and topology, performs energy minimization, gradual heating,
equilibration, and saves the final minimized structure as pdb and xml openMM state files.
"""

# Standard library imports
import random
import numpy as np


# Third-party imports
import openmm
from openmm.app import PDBFile
from openmm.unit import kelvin

# Custom imports
from MDwizard.utils import fileparser
from MDwizard.utils import simulation_util
from MDwizard.utils.fileparser import time_tracker
from MDwizard.utils import info_logger
import logging

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Helper Functions
# --------------------------------------------------------------------------


def energy_force_post_simulation(simulation):
    """Calculates and prints the potential energy and top 10 force magnitudes after simulation."""
    potential_energy = simulation.context.getState(getEnergy=True).getPotentialEnergy()
    # Calculate the magnitude of the force vectors and find the maximum
    forces = simulation.context.getState(
        getForces=True
    ).getForces()  # This is a list of Vec3 objects
    max_force_magnitude = [(f.x**2 + f.y**2 + f.z**2) ** 0.5 for f in forces]
    top_10_force_magnitudes = np.sort(max_force_magnitude)[-10:]
    logger.info(f"Potential Energy after Minimization: {potential_energy}")
    logger.info(
        f"Maximum Force Magnitude after Minimization: {top_10_force_magnitudes}"
    )


def describe_state(state: openmm.State, name: str = "State"):
    """Prints the potential energy and maximum force for a given state."""
    max_force = max(np.sqrt(v.x**2 + v.y**2 + v.z**2) for v in state.getForces())
    logger.info(
        f"{name} has energy {round(state.getPotentialEnergy()._value, 2)} kJ/mol "
        f"with maximum force {round(max_force, 2)} kJ/(mol nm)"
    )


def _deduplicate_pdb_ids(topology):
    """
    Walk the ENTIRE topology (every chain, in order) and guarantee every
    atom ends up with a unique (chain.id, residue.id, atom.name) triple --
    the exact combination OpenMM's own PDB reader uses to decide two atom
    records are "the same atom" and silently merge/drop the surplus on
    re-read. See run_solvation.py's/run_forcefield_parameterization.py's
    own copies of this function for the full explanation (water's oxygen
    being literally named "O", the same as a protein backbone carbonyl
    oxygen, is the clearest concrete way this bites once keepIds=True is
    in use -- see save_min_structure below).

    Atoms are iterated in the topology's own existing order, so whichever
    residue is encountered FIRST for a given (chain.id, residue.id)
    always keeps its id untouched; only a LATER colliding residue gets
    bumped to a fresh id within its own chain. This is the LAST write in
    the pipeline before a structure gets loaded for visualization
    (emin.pdb), so it's worth having this safety net here too even though
    run_solvation.py already runs the same pass earlier -- in case
    anything between there and here ever introduces a new collision.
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
            f"(chain, residue, atom name) collisions (protein numbering itself is "
            f"never touched by this)."
        )
    return n_renumbered


def save_min_structure(simulation, emin_pdb_output, emin_xml_output):
    """Saves the minimized structure as PDB and XML files."""
    positions = simulation.context.getState(getPositions=True).getPositions()
    # Final safety net before writing: guarantee no two atoms in the
    # topology share a (chain, residue, atom name) triple -- see
    # _deduplicate_pdb_ids above.
    _deduplicate_pdb_ids(simulation.topology)
    # keepIds=True -- see run_solvation.py's PDBFile.writeFile() call for
    # the full explanation. This is the LAST write in the pipeline before
    # a structure gets loaded for visualization (emin.pdb), so it's the
    # one place this bug is most visible: without keepIds=True here,
    # OpenMM's PDB writer discards the Topology's real chain/residue IDs
    # and renumbers everything sequentially from 1, no matter how
    # correctly those IDs were preserved at every earlier step.
    PDBFile.writeFile(simulation.topology, positions, open(emin_pdb_output, "w"), keepIds=True)
    simulation.saveState(emin_xml_output)


# --------------------------------------------------------------------------
# Main Simulation Setup
# --------------------------------------------------------------------------


@time_tracker
def main(config):
    logger.info("========================================================")
    logger.info("Energy Minimization")
    logger.info("========================================================")

    # Load OpenFF topology of solvated system
    pdb = PDBFile(config["path_openff_interchange"])
    omm_system, omm_top, _ = fileparser.load_files(
        config["path_openmm_system"], config["path_openmm_topology"]
    )

    # Optional position restraints during minimisation + heating, relative to the input structure.
    restraint_k = float(config.get("emin_restraint_k") or 0.0)
    if restraint_k > 0:
        restraint_force, _n = simulation_util.setup_position_restraints(
            omm_top, pdb.positions, restraint_k
        )
        omm_system.addForce(restraint_force)
        logger.info(f"Minimisation + heating: RESTRAINED (k = {restraint_k:g} kJ/mol/nm^2)")
    else:
        logger.info("Minimisation + heating: no position restraints")

    # Set up simulation using flat config structure
    emin_simulation = simulation_util.setup_simulation(
        omm_system,
        omm_top,
        config["platform_name"],
        {"Precision": config["platform_precision"]},
        config["integrator_temperature"],
        config["integrator_friction"],
        config["integrator_timestep"],
    )

    # Reproducibility: seed the Langevin noise and every velocity draw during
    # heating. md_seed=None keeps the old behaviour (OpenMM picks random seeds).
    seed = config.get("md_seed")
    seed_rng = None
    if seed is not None:
        seed = int(seed)
        emin_simulation.integrator.setRandomNumberSeed(seed)
        emin_simulation.context.reinitialize()
        seed_rng = random.Random(seed)
        logger.info(f"RANDOM SEED (minimization/heating stage): {seed}")
    else:
        logger.info("RANDOM SEED (minimization/heating stage): not set (OpenMM random)")

    emin_simulation.context.setPositions(
        pdb.positions
    )

    # Initial minimization before heating
    logger.info("Starting Energy Minimization...")
    emin_simulation.minimizeEnergy()
    initial_state = emin_simulation.context.getState(getEnergy=True, getForces=True)
    describe_state(initial_state, "Initial minimized state")

    # Gradual heating process to prevent energy spikes and to let the system naturally adapt to new temperature.
    logger.info("Gradual Heating Process...")
    # The Langevin thermostat's own target is set to each stage's temperature, so
    # the system really follows the ramp. (Redrawing velocities alone is not
    # enough: with the integrator fixed at the final temperature, the thermostat
    # pulls every stage to that temperature within ~1 ps.) Restored below.
    heating_temps = list(range(0, config["emin_target_temp"] + 1, config["emin_heating_step"]))
    ramp_ps = len(heating_temps) * config["emin_heating_interval"] * config["integrator_timestep"]
    logger.info(
        f"Heating schedule: {len(heating_temps)} stage(s) of {config['emin_heating_interval']} "
        f"steps, 0 -> {heating_temps[-1]} K in {config['emin_heating_step']} K increments "
        f"(~{ramp_ps:.1f} ps), then hold at {config['integrator_temperature']} K "
        f"for {config['emin_steps']} steps"
    )
    for temp in heating_temps:
        # 1 K floor: a Langevin target of exactly 0 K is avoided; velocities at
        # the first stage are still drawn at `temp` itself.
        emin_simulation.integrator.setTemperature(max(float(temp), 1.0) * kelvin)
        if seed_rng is not None:
            emin_simulation.context.setVelocitiesToTemperature(
                temp * kelvin, seed_rng.randrange(1, 2**31 - 1)
            )
        else:
            emin_simulation.context.setVelocitiesToTemperature(temp * kelvin)
        emin_simulation.step(config["emin_heating_interval"])
        current_state = emin_simulation.context.getState(getEnergy=True, getForces=True)
        describe_state(current_state, f"Heating at {temp}K")

    # Back to the production target temperature for the hold stage (and so every
    # later stage that reuses this integrator setting sees the configured value).
    emin_simulation.integrator.setTemperature(config["integrator_temperature"] * kelvin)

    # Final equilibration
    logger.info(f"Final Equilibration at {config['emin_target_temp']}K...")
    emin_simulation.step(config["emin_steps"])

    # Final minimization. Adjusts atomic positions to reduce energy without considering time evolution.
    logger.info("Final Energy Minimization...")
    emin_simulation.minimizeEnergy()
    final_state = emin_simulation.context.getState(getEnergy=True, getForces=True)
    describe_state(final_state, "Final minimized state")

    save_min_structure(
        emin_simulation, config["path_emin_structure"], config["path_emin_state"]
    )

    logger.info(
        f"Energy Minimization and Equilibration Complete! File saved to: {config['path_emin_structure']}"
    )


# ------------------------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    main()
