from datetime import datetime
from MDwizard.main import (
    run_solvation,
    run_forcefield_parameterization,
    run_energy_minimization,
    run_simulation,
    run_mmpbsa,
)
from MDwizard.utils.config import create_config
from MDwizard.utils.clean_pdb_connect import remove_pdb_conect_and_rename_chain
from MDwizard.utils import info_logger
from MDwizard.utils import amber_files
import json
import secrets
import os
import time
import logging


logger = logging.getLogger(__name__)

# Sub-folder (next to the production outputs) that holds the NPT stage's
# files. Kept separate on purpose: run_mmpbsa.get_last_final_dcd() globs only
# the production folder, so NPT-equilibration frames can never be picked up
# by MM/PBSA or the analysis by accident.
NPT_SUBDIR = "npt_equilibration"
_MD_PATH_KEYS = (
    "path_md_state",
    "path_md_trajectory",
    "path_md_image",
    "path_md_checkpoint",
    "path_md_log",
)


def _make_npt_config(config, npt_steps, subdir=NPT_SUBDIR):
    """Copy of `config` for the NPT equilibration stage.

    Same system and settings as production, except: barostat on, its own
    length, its own output folder, and ~500 saved frames (enough to plot
    density / volume convergence without writing a huge trajectory).
    """
    npt_config = dict(config)
    npt_dir = os.path.join(os.path.dirname(config["path_md_trajectory"]), subdir)
    for key in _MD_PATH_KEYS:
        npt_config[key] = os.path.join(npt_dir, os.path.basename(config[key]))
    npt_config["md_npt"] = True
    npt_config["md_steps"] = int(npt_steps)
    npt_config["md_save_interval"] = max(1, int(npt_steps) // 500)
    return npt_config


def quickrun(
    protein_file,
    ligand_file=None,
    nsteps=1000,
    npt_equilibration=True,
    npt_steps=50000,
    seed=None,
    restraint_k=0.0,
    npt_free_steps=0,
    **kwargs,
):
    """Run a quick molecular dynamics simulation with customizable parameters.

    Stages: solvation -> parameterization -> minimization + NVT heating ->
    [NPT equilibration] -> production.

    Args:
        protein_file (str): Path to protein PDB file
        ligand_file (str, optional): Path to ligand file. Defaults to None.
        nsteps (int, optional): Number of PRODUCTION MD steps. Defaults to 1000.
        npt_equilibration (bool, optional): Run a separate NPT equilibration
            stage (barostat on, box relaxes to the target density) between
            minimization/heating and production. Production then starts from
            the NPT stage's final positions, velocities and box. Defaults to
            True. Set False to go straight from heating to production.
        npt_steps (int, optional): Number of MD steps for the NPT stage
            (ignored if npt_equilibration is False). Defaults to 50000
            (100 ps at a 2 fs timestep). Its files are written to an
            "npt_equilibration" folder next to the production outputs.
        seed (int, optional): Base random seed. If None, a fresh random one is
            drawn. Heating uses `seed`, NPT equilibration `seed+1`, production
            `seed+2` (thermostat noise, barostat, initial velocities). All are
            printed in the log and saved to seeds.json next to the outputs.
            Use a different seed for each replicate.
        restraint_k (float, optional): Position-restraint force constant in kJ/mol/nm^2
            (1000 = the common GROMACS default, ~2.4 kcal/mol/A^2). 0 (default) = no restraints.
            If > 0, the protein backbone (N, CA, C, O) and all ligand/cofactor heavy atoms are held
            to their starting positions during minimisation + heating and during the NPT
            equilibration stage, and are released afterwards. Production is never restrained.
        npt_free_steps (int, optional): With restraints on, number of steps of an extra
            UNRESTRAINED NPT stage run after the restrained one and before production
            (e.g. 50000 = 100 ps at 2 fs). 0 = none. Ignored when restraint_k is 0.
        **kwargs: Additional configuration parameters. Can include any parameter supported by create_config:

            Platform Settings:
                platform_name (str): Platform for computation. Default: "CPU". Options: ['CPU', 'CUDA']
                platform_precision (str): Precision mode. Default: "mixed". Options: ['single', 'mixed', 'double']

            Integrator Settings:
                integrator_temperature (float): Temperature in Kelvin. Default: 300.0
                integrator_friction (float): Friction coefficient in ps^-1. Default: 1.0
                integrator_timestep (float): Time step in ps. Default: 0.002

            Solvation Settings:
                solv_box_buffer (float): Buffer size in angstroms. Default: 2.5
                solv_ionic_strength (float): Ionic strength in molar. Default: 0.15
                solv_positive_ion (str): Type of positive ion. Default: "Na+"
                solv_negative_ion (str): Type of negative ion. Default: "Cl-"
                solv_model (str): Water model. Default: "tip3p"
                solv_pH (float): pH of the solvent. Default: 7.0

            MD Simulation Settings:
                md_save_interval (int): Save interval for trajectory. Default: 10
                md_pressure (float): Pressure in atmospheres. Default: 1.0
                md_anisotropic (bool): Use anisotropic pressure. Default: False
                md_barostat_freq (int): Barostat frequency. Default: 25
                md_harmonic_restraint (bool): old CA-only restraint option. Default: False (use restraint_k instead)
                md_load_state (bool): Load previous state if available. Default: True
                md_restrained_residues (list): List of residues to restrain. Default: []
                md_npt (bool): Barostat during PRODUCTION (NPT vs NVT). Default: False.
                    Independent of npt_equilibration, which always uses a barostat.

            And many more - see create_config documentation for full list.
    """
    if npt_equilibration and int(npt_steps) < 1:
        raise ValueError(
            f"npt_steps must be >= 1 when npt_equilibration is True (got {npt_steps})."
        )

    restraint_k = float(restraint_k or 0.0)
    npt_free_steps = int(npt_free_steps or 0)
    if restraint_k < 0 or npt_free_steps < 0:
        raise ValueError("restraint_k and npt_free_steps must be >= 0.")
    if restraint_k > 0 and not npt_equilibration:
        logger.warning("restraint_k > 0 but npt_equilibration is off: only minimisation + heating are restrained.")
    if restraint_k <= 0:
        npt_free_steps = 0

    # Create configuration with all provided parameters
    config = create_config(
        protein_file=protein_file, ligand_file=ligand_file, md_steps=nsteps, **kwargs
    )

    if seed is None:
        seed = secrets.randbelow(2**31 - 100) + 1
    seed = int(seed)
    seeds = {"heating": seed, "npt_equilibration": seed + 1, "production": seed + 2,
             "npt_unrestrained": seed + 3}
    config["md_seed"] = seeds["heating"]
    logger.info("RANDOM SEEDS: base=%d  heating=%d  npt=%d  production=%d",
                seed, seeds["heating"], seeds["npt_equilibration"], seeds["production"])
    try:
        seed_dir = os.path.dirname(config["path_md_state"]) or "."
        os.makedirs(seed_dir, exist_ok=True)
        with open(os.path.join(seed_dir, "seeds.json"), "w") as f:
            json.dump({"base_seed": seed, **seeds,
                       "restraint_k_kj_mol_nm2": restraint_k,
                       "restrained_stages": (["heating"] + (["npt_equilibration"] if npt_equilibration else []))
                                            if restraint_k > 0 else [],
                       "npt_unrestrained_steps": npt_free_steps,
                       "npt_steps": int(npt_steps) if npt_equilibration else 0}, f, indent=2)
    except Exception as e:
        logger.warning("Could not write seeds.json (%s); seeds are in the log above.", e)

    logger.info("-" * 80)
    logger.info(" MDwizard Simulation")
    logger.info(
        "MDwizard Perform MD Simulation of Protein(AMBER) + Ligand(OpenFF) with Explicit Water Solvation"
    )
    logger.info("MDwizard is heavily inspired by UNOMD, OPENMM and OPENFF")
    logger.info("MDwizard Version: 1.0.0 ")
    logger.info("Author: Muzammil Kabier")
    logger.info("-" * 80)
    start = time.time()
    run_solvation.add_water(config=config)
    run_forcefield_parameterization.main(config)
    config["emin_restraint_k"] = restraint_k      # minimisation + heating only
    config["md_restraint_k"] = 0.0                # production is never restrained
    run_energy_minimization.main(config)

    production_start_state = None  # None -> run_simulation falls back to path_emin_state
    if npt_equilibration:
        timestep_ps = config["integrator_timestep"]
        logger.info(
            "NPT equilibration: %s steps (%.1f ps) at %s bar, %s K",
            npt_steps,
            int(npt_steps) * timestep_ps,
            config["md_pressure"],
            config["integrator_temperature"],
        )
        npt_config = _make_npt_config(config, npt_steps)
        npt_config["md_seed"] = seeds["npt_equilibration"]
        npt_config["md_restraint_k"] = restraint_k
        npt_outputs = run_simulation.main(
            npt_config,
            strip_state_parameters=True,
            stage_name="NPT EQUILIBRATION" + (" (RESTRAINED)" if restraint_k > 0 else ""),
        )
        production_start_state = npt_outputs["state"]
        logger.info("NPT equilibration done. Log (check volume/density): %s", npt_outputs["log"])

        if restraint_k > 0 and npt_free_steps > 0:
            logger.info("Unrestrained NPT stage: %s steps (%.1f ps)", npt_free_steps,
                        npt_free_steps * config["integrator_timestep"])
            free_config = _make_npt_config(config, npt_free_steps, subdir=NPT_SUBDIR + "_unrestrained")
            free_config["md_seed"] = seeds["npt_unrestrained"]
            free_config["md_restraint_k"] = 0.0
            free_outputs = run_simulation.main(
                free_config,
                starting_state_path=production_start_state,
                strip_state_parameters=True,
                stage_name="NPT EQUILIBRATION (UNRESTRAINED)",
            )
            production_start_state = free_outputs["state"]
            logger.info("Unrestrained NPT done. Log (check volume/density): %s", free_outputs["log"])
    else:
        logger.info("NPT equilibration skipped (npt_equilibration=False).")

    config["md_seed"] = seeds["production"]
    run_simulation.main(config, starting_state_path=production_start_state)
    end = time.time()
    totaltime = end - start
    logger.info("Total Time for MD Simulation: %s", totaltime)
    remove_pdb_conect_and_rename_chain(config["path_emin_structure"])  

    if config["mmpbsa"]:
        amber_files.export_prmtop(config)
        run_mmpbsa.main(config)
    elif config["export_prmtop"]:
        amber_files.export_prmtop(config)

def main():
    pass

if __name__ == "__main__":
    main()