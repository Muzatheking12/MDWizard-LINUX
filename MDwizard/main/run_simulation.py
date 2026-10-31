"""This script performs simulation of a molecular system using OpenMM."""

# Standard library imports
from collections import deque
from pathlib import Path
import os
import time

# Third-party imports
import mdtraj as md
from openmm import XmlSerializer

# Custom imports
from MDwizard.utils import fileparser, simulation_util, dcd_image
from MDwizard.utils.fileparser import time_tracker
from MDwizard.utils import info_logger
import logging

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Helper Functions
# --------------------------------------------------------------------------


def next_free_state(path: str) -> str:
    """Return a file name with an incremented _N postfix.

    Rules
    -----
    1.  If <path> has no postfix         -> create _0, _1, … until free.
    2.  If <path> ends in _N (integer)   -> bump N until the name is free.
    """
    p = Path(path)
    parent = p.parent
    parent.mkdir(parents=True, exist_ok=True)  # ensure folder exists

    stem, suffix = p.stem, p.suffix  # 'md_state_1', '.xml'

    # Split at the *last* underscore
    if "_" in stem and stem.rsplit("_", 1)[1].isdigit():
        core, num = stem.rsplit("_", 1)
        num = int(num) + 1  # start with next integer
    else:
        core, num = stem, 0  # start fresh at _0

    # Bump until we find a non-existing file
    while True:
        new_path = parent / f"{core}_{num}{suffix}"
        if not new_path.exists():
            return str(new_path)
        num += 1


@time_tracker
def run_simulation(config, simulation, equilibration_only, stage_name="Simulation"):
    if equilibration_only:
        """Runs NVT equilibration with monitoring of convergence."""
        # Initialize monitoring queues
        temp_window = deque(maxlen=config["monitor_window"])
        energy_window = deque(maxlen=config["monitor_window"])

        logger.info("Starting Equilibration...")
        for step in range(0, config["md_steps"], config["md_save_interval"]):
            simulation.step(config["md_save_interval"])

            # Stops equilibration if temperature and energy are within thresholds
            if simulation_util.check_equilibration(
                simulation,
                config["monitor_temp_threshold"],
                config["monitor_energy_threshold"],
                temp_window,
                energy_window,
                config["monitor_window"],
            ):
                break
    else:
        logger.info(f"Starting {stage_name}...")
        simulation.step(config["md_steps"])
        logger.info(f"{stage_name} Complete!")


# --------------------------------------------------------------------------
# Main Simulation Setup
# --------------------------------------------------------------------------


def main(
    config=None,
    starting_state_path=None,
    starting_checkpoint_path=None,
    equilibration_only=False,
    strip_state_parameters=False,
    stage_name="MD SIMULATION",
):
    """Run one MD stage (NPT equilibration or production, depending on config).

    stage_name: heading used in the log ("NPT EQUILIBRATION" for the NPT stage,
        "MD SIMULATION" for production).

    strip_state_parameters: if True, the final state XML is written WITHOUT
        context parameters (positions, velocities and box vectors only).
        Needed for the NPT equilibration stage: a state saved from a system
        that has a barostat carries the barostat's "MonteCarloPressure"
        parameter, and loading it into a system WITHOUT a barostat (e.g. an
        NVT production run) would raise. Box vectors are always kept.

    Returns a dict with the paths of the files this stage actually wrote
    (state, trajectory, image, checkpoint, log), so the next stage can pick
    up the exact state file instead of guessing the auto-numbered name.
    """
    logger.info("========================================================")
    logger.info(stage_name)
    logger.info("========================================================")

    # --------------------------------------------------------------------------
    # Setup simulation
    # --------------------------------------------------------------------------
    omm_system, omm_top, off_top = fileparser.load_files(
        config["path_openmm_system"], config["path_openmm_topology"]
    )
    # simulation_util.print_constraint_info(omm_system, omm_top) # Uncomment to print constraint information

    if config["md_npt"]:
        # Set up barostat using flat config structure
        barostat = simulation_util.setup_barostat(
            config["integrator_temperature"],
            config["md_pressure"],
            config["md_barostat_freq"],
            config["md_anisotropic"],
        )
        if config.get("md_seed") is not None:
            barostat.setRandomNumberSeed(int(config["md_seed"]))
        omm_system.addForce(barostat)

    if config["md_harmonic_restraint"]:
        force_restraints = simulation_util.setup_force_restraints(
            reference_structure=config["path_emin_structure"],
            residue_indices=config["md_restrained_residues"],
        )
        omm_system.addForce(force_restraints)

    # Position restraints for this stage (md_restraint_k > 0), relative to the structure the stage starts from.
    restraint_k = float(config.get("md_restraint_k") or 0.0)
    if restraint_k > 0:
        if starting_checkpoint_path is not None and starting_state_path is None:
            raise ValueError("md_restraint_k needs a starting state file (not a checkpoint) for its reference positions.")
        reference_state = starting_state_path or config["path_emin_state"]
        with open(reference_state) as handle:
            reference_positions = XmlSerializer.deserialize(handle.read()).getPositions()
        restraint_force, _n = simulation_util.setup_position_restraints(
            omm_top, reference_positions, restraint_k
        )
        omm_system.addForce(restraint_force)
        logger.info(f"{stage_name}: RESTRAINED (k = {restraint_k:g} kJ/mol/nm^2, reference = {reference_state})")
    else:
        logger.info(f"{stage_name}: no position restraints")

    # Set up simulation using config
    simulation = simulation_util.setup_simulation(
        omm_system,
        omm_top,
        config["platform_name"],
        {"Precision": config["platform_precision"]},
        config["integrator_temperature"],
        config["integrator_friction"],
        config["integrator_timestep"],
    )

    # Reproducibility: seed the Langevin thermostat noise (and, above, the
    # barostat). The value is written to the run log so it can be reported.
    stage_seed = config.get("md_seed")
    if stage_seed is not None:
        simulation.integrator.setRandomNumberSeed(int(stage_seed))
        simulation.context.reinitialize()
        logger.info(
            f"RANDOM SEED (initial velocities + thermostat{' + barostat' if config['md_npt'] else ''}"
            f", md_npt={config['md_npt']}, steps={config['md_steps']}): {int(stage_seed)}"
        )
    else:
        logger.info("RANDOM SEED: not set (OpenMM chose random seeds; not reproducible)")

    # --------------------------------------------------------------------------
    # Load state or checkpoint and setup reporters
    # --------------------------------------------------------------------------
    if starting_state_path is None and starting_checkpoint_path is None:
        starting_state_path = config["path_emin_state"]
        logger.info(
            f"No starting state or checkpoint provided. Using {starting_state_path}"
        )

    simulation = simulation_util.load_state_or_checkpoint(
        simulation,
        temp=config["integrator_temperature"],
        state_file=starting_state_path,
        checkpoint_file=starting_checkpoint_path,
        seed=config.get("md_seed"),
    )

    path_md_state = next_free_state(config["path_md_state"])
    path_md_trajectory = next_free_state(config["path_md_trajectory"])
    path_md_image = next_free_state(config["path_md_image"])
    path_md_checkpoint = next_free_state(config["path_md_checkpoint"])
    path_md_log = next_free_state(config["path_md_log"])

    # Set up reporters
    simulation_util.setup_reporters(
        simulation,
        path_md_log,
        path_md_trajectory,
        path_md_checkpoint,
        config["md_save_interval"],
        config["md_steps"],
    )

    # --------------------------------------------------------------------------
    # Simulation
    # --------------------------------------------------------------------------

    run_simulation(config, simulation, equilibration_only, stage_name=stage_name.title())
    logger.info("Saving state and image...")
    if strip_state_parameters:
        state = simulation.context.getState(getPositions=True, getVelocities=True)
        with open(path_md_state, "w") as f:
            f.write(XmlSerializer.serialize(state))
    else:
        simulation.saveState(path_md_state)

    import gc
    simulation.reporters.clear()
    del simulation
    gc.collect()
    print("Trajectory:", path_md_trajectory)
    print("Exists:", os.path.exists(path_md_trajectory))
    print("Size:", os.path.getsize(path_md_trajectory))
    time.sleep(2)

    print("Size after sleep:", os.path.getsize(path_md_trajectory))
    # --- FIX: use the topology that was ACTUALLY used to build this run's
    # System (omm_top, loaded once at the top of main() from
    # path_openmm_system/path_openmm_topology), converted to an mdtraj
    # Topology, instead of re-reading config["path_openff_interchange"]
    # from disk here. That file is written by a SEPARATE script
    # (run_forcefield_parameterization.py) and its water count is not
    # guaranteed identical between separate runs -- if it gets regenerated
    # by ANY other invocation while this simulation is still running
    # (a run can take hours), imaging would silently pick up a topology
    # that no longer matches this exact trajectory. Using the in-memory
    # omm_top instead makes this immune to that regardless of what
    # happens to any file on disk during the run. ---
    mdtraj_topology = md.Topology.from_openmm(omm_top)
    dcd_image.image_molecules(
        path_md_trajectory, mdtraj_topology, path_md_image,
    )

    logger.info(f"{stage_name}: files saved to:")
    logger.info(f"OpenMM State XML file: {path_md_state}")
    logger.info(f"OpenMM DCD Trajectory file: {path_md_trajectory}")
    logger.info(f"OpenMM Checkpoint file: {path_md_checkpoint}")
    logger.info(f"OpenMM Log file: {path_md_log}")

    return {
        "state": path_md_state,
        "trajectory": path_md_trajectory,
        "image": path_md_image,
        "checkpoint": path_md_checkpoint,
        "log": path_md_log,
    }

# --------------------------------------------------------------------------
# Main Execution
# --------------------------------------------------------------------------
if __name__ == "__main__":
    main()
