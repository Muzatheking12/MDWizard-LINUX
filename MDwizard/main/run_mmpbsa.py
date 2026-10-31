"""Script for converting OpenMM/OpenFF molecular systems to AMBER format for MM/PBSA calculations.

This script provides functionality to:
1. Convert OpenMM/OpenFF molecular systems to AMBER format (prmtop/inpcrd)
2. Validate the resulting AMBER topology files
3. Handle force field parameters and bond types
4. Support both protein-ligand complexes and standalone molecules

The script includes robust error checking for:
- Bonds with missing type information
- Ligand parameter issues
- Counts number of molecules in the system

The conversion process uses OpenFF's Interchange to handle force field parameters
and ParmEd for the final AMBER format conversion. It supports the ff14SB force field
with OpenFF impropers for proteins and SMIRNOFF for ligands.

Note: The script is specifically designed to handle systems that will be used
for MM/PBSA calculations, ensuring proper handling of constrained bonds and
force field parameters.

"""

# Standard library imports
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Set, Union
import subprocess
import glob

# Custom imports
from MDwizard.utils.fileparser import time_tracker
from MDwizard.utils import amber_files
from MDwizard.utils import info_logger
import logging

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------------------------


def get_last_final_dcd(config):
    """Getting the last final dcd file.

    *** FIXED glob pattern *** The actual naming convention (confirmed from
    run_simulation.py's saved output, e.g. "md_final_trajectory_id_1.dcd")
    is "<prefix>_final_trajectory_id_<n>.dcd" -- the old pattern
    "final_md*.dcd" required the filename to START with "final_md", which
    never matches "md_final_trajectory_id_*.dcd" and always returned an
    empty list, causing IndexError on dcd_files[-1].
    """
    try:
        trajectory_dir = os.path.dirname(config["path_md_image"])
        dcd_files = glob.glob(os.path.join(trajectory_dir, "*final_trajectory_id_*.dcd"))
        if not dcd_files:
            raise FileNotFoundError(
                f"No '*final_trajectory_id_*.dcd' files found in {trajectory_dir}. "
                f"Has run_simulation.py completed and saved a final trajectory yet?"
            )
        dcd_files.sort(key=os.path.getmtime)
        logger.info(f"Last final dcd file: {dcd_files[-1]}")
        return dcd_files[-1]
    except Exception as e:
        logger.error(f"Error getting last final dcd file: {e}")
        raise 
    
def clean_mmpbsa_files():
    """Cleaning the mmpbsa files."""
    script_dir = Path(__file__).resolve().parents[3]
    for file in script_dir.glob("_MMPBSA*"):
        try:
            file.unlink()
            logger.info(f"Deleted: {file}")
        except Exception as e:
            logger.error(f"Could not delete {file}: {e}")

def create_mmpbsa_input_file(config):
    """Creating the mmpbsa input file.

    startframe/endframe/interval control which frames of the trajectory
    MMPBSA.py/cpptraj actually process (see make_trajs.py's Trajectory.Setup):
      - startframe: first frame to include (1-indexed). Default: 1
        (MMPBSA.py's own default -- not previously set explicitly here).
      - endframe: last frame to include. Default: 100 (previous hardcoded
        value).
      - interval: only take every Nth frame between start/end. Default: 10
        (previous hardcoded value) -- e.g. interval=10 over a 1000-frame
        trajectory processes 100 frames (unless capped earlier by endframe).

    All three are configurable via config["mmpbsa_startframe"] /
    config["mmpbsa_endframe"] / config["mmpbsa_interval"].
    """
    startframe = config.get("mmpbsa_startframe", 1)
    endframe = config.get("mmpbsa_endframe", 100)
    interval = config.get("mmpbsa_interval", 10)

    try:
        with open(config["path_mmpbsa_in"], "w") as f:
            f.write("&general\n")
            f.write(f"startframe = {startframe},\n")
            f.write(f"endframe   = {endframe},\n")
            f.write(f"interval   = {interval},\n")
            f.write("verbose    = 2,\n")
            f.write("keep_files=2,\n")
            f.write("strip_mask= :HOH:CL:NA,\n")
            f.write("\n")
            f.write("/\n")
            f.write("&gb\n")
            f.write("igb=2, saltcon=0.150,\n")
            f.write("/\n")
            f.write("&pb\n")
            f.write("istrng=0.150,inp=2, radiopt=0, prbrad=1.4,\n")
            f.write("/\n")
        logger.info(
            f"Successfully created mmpbsa input file: {config['path_mmpbsa_in']} "
            f"(startframe={startframe}, endframe={endframe}, interval={interval})"
        )
    except Exception as e:
        logger.error(f"Error creating mmpbsa input file: {e}")
        raise 


# ------------------------------------------------------------------------------
# Amber Tools
# ------------------------------------------------------------------------------
amberhome = os.environ.get("AMBERHOME")

if amberhome is None:
    raise EnvironmentError("AMBERHOME environment variable is not set.")

bin_dir = os.path.join(amberhome, "bin")

mmpbsa = os.path.join(bin_dir, "MMPBSA.py")
ante_mmpbsa = os.path.join(bin_dir, "ante-MMPBSA.py")

if not os.path.isfile(mmpbsa):
    raise FileNotFoundError(f"Could not find {mmpbsa}")

if not os.path.isfile(ante_mmpbsa):
    raise FileNotFoundError(f"Could not find {ante_mmpbsa}")

# NOTE: no custom subprocess `env=` is needed here. The batch script that
# launches this pipeline already does a proper `conda activate` before
# running Python, so sys.executable, AMBERHOME, and every installed
# package are already correct in THIS process's environment -- and
# subprocess.run() inherits the full parent environment by default
# (env=None), so ante-MMPBSA.py/MMPBSA.py get all of that for free. An
# earlier version of this file manually prepended extra PATH/PYTHONPATH
# entries here as a defensive attempt at "Error: parmed cannot be found!",
# but that turned out not to be the actual cause (see ante-MMPBSA.py's own
# fix -- the real issues were the parmed.exe launcher stub needing its
# companion parmed-script.py, and unquoted paths with spaces in ParmEd's
# own interactive command parser). Removed as unnecessary complexity.


def _wait_for_stable_files(paths, timeout=120.0, poll_interval=1.0, stable_checks=3, log_every=5.0):
    """
    Block until every path in `paths` can actually be OPENED for reading,
    `stable_checks` times in a row.

    WHY THIS IS NEEDED: ante-MMPBSA.py can report success (exit code 0,
    "Done creating ... topology file!") for a .prmtop file that
    MMPBSA.py -- launched immediately afterward -- then fails to open
    ("Could not open ... for reading"), even though the file DOES exist
    moments later when checked by hand. This is a race condition, most
    likely one of:
      1. Windows file-locking/AV scanning locking a freshly-written file
         right after creation.
      2. The `parmed.exe` console-script launcher stub (see run_ante_mmpbsa)
         not synchronously blocking until the REAL delegated Python process
         has finished writing/closing the file before the stub itself
         returns -- so ante-MMPBSA.py's `process.wait()` can return
         "success" slightly before the write is actually complete.

    *** FIXED: check openability directly, not size stability ***
    The first version of this function polled `os.path.getsize()` for
    stability. That's the WRONG proxy: on Windows, `getsize()` can succeed
    off directory-entry metadata even while a file is actively locked
    against being OPENED by another process/handle -- which is exactly the
    operation that's actually failing downstream (MMPBSA.py calling
    `open()`). A 30s timeout on that proxy check timed out on all three
    files simultaneously in practice, consistent with the lock genuinely
    still being held rather than a brief scan. This version instead
    attempts the SAME operation that's actually failing -- opening the file
    for reading -- and treats a successful open+read+close as the signal,
    which directly tests the real failure mode instead of a proxy for it.
    Timeout is also increased (120s default) and progress is logged
    periodically so a long wait is visible rather than looking hung.

    Raises TimeoutError if any path isn't openable within `timeout` seconds.
    """
    start = time.time()
    last_logged = start
    stable_counts = {p: 0 for p in paths}
    last_error = {p: None for p in paths}

    while time.time() - start < timeout:
        all_stable = True
        for p in paths:
            try:
                with open(p, "rb") as f:
                    f.read(1)
                stable_counts[p] += 1
                last_error[p] = None
            except OSError as e:
                stable_counts[p] = 0
                last_error[p] = str(e)
            if stable_counts[p] < stable_checks:
                all_stable = False

        if all_stable:
            logger.info(f"Confirmed all output files are openable: {paths}")
            return

        now = time.time()
        if now - last_logged >= log_every:
            not_ready = {p: last_error[p] for p in paths if stable_counts[p] < stable_checks}
            logger.info(
                f"Still waiting on {len(not_ready)}/{len(paths)} output file(s) to become "
                f"openable ({now - start:.0f}s elapsed): {not_ready}"
            )
            last_logged = now

        time.sleep(poll_interval)

    unstable = {p: last_error[p] for p in paths if stable_counts[p] < stable_checks}
    raise TimeoutError(
        f"Timed out after {timeout}s waiting for output file(s) to become openable: "
        f"{unstable}. This may indicate ante-MMPBSA.py silently failed to write one "
        f"of these despite exiting with code 0, or a persistent file lock (e.g. "
        f"antivirus) that never released."
    )

@time_tracker
def run_ante_mmpbsa(config) -> None:
    """Preparing the amber input topology files for the MMPBSA calculation."""

    command = [
        sys.executable,
        ante_mmpbsa,
        "-p",
        config["path_amber_solvated"],
        "-c",
        config["path_amber_complex"],
        "-r",
        config["path_amber_receptor"],
        "-l",
        config["path_amber_ligand"],
        "-s",
        ":HOH:CL:NA",
        # *** UPDATED: ":UNK" -> ":LIG" *** run_forcefield_parameterization.py
        # now explicitly renames the ligand's residue to "LIG" (and each
        # cofactor to its own distinct name, e.g. "FAD"), instead of
        # everything defaulting to the same generic "UNK". Using ":UNK" here
        # would previously have risked pulling any genuinely-unresolved
        # protein residue (a real, different thing) OR a cofactor into the
        # "ligand" group when ante-MMPBSA.py splits the complex --
        # corrupting the MM/PBSA energy decomposition, not just a label.
        "-n",
        ":LIG",
        "--radii",
        "mbondi2",
    ]

    logger.info("Running ante-MMPBSA.py with the following command:")
    logger.info(" ".join(command))

    # *** FIXED: re-raise on failure instead of silently swallowing it ***
    # Previously these except blocks only logged and returned, so main()
    # would proceed straight into run_mmpbsa() using amber_complex.prmtop /
    # amber_receptor.prmtop / amber_ligand.prmtop files that this failed
    # step never actually created -- turning one clear failure into a
    # confusing, unrelated-looking crash two steps later.
    try:
        subprocess.run(command, check=True)
        logger.info(" ante-MMPBSA.py ran successfully.")
    except subprocess.CalledProcessError as e:
        logger.error(f" ante-MMPBSA.py failed with return code {e.returncode}")
        raise
    except FileNotFoundError:
        logger.error("ante-MMPBSA.py not found. Is it installed and in your PATH?")
        raise

@time_tracker
def run_mmpbsa(config) -> None:
    """Running the MMPBSA calculation."""

    last_final_dcd = get_last_final_dcd(config)

    command = [
        sys.executable,
        mmpbsa,
        "-O",
        "-i",
        config["path_mmpbsa_in"],
        "-o",
        config["path_mmpbsa_results"],
        "-sp",
        config["path_amber_solvated"],
        "-cp",
        config["path_amber_complex"],
        "-rp",
        config["path_amber_receptor"],
        "-lp",
        config["path_amber_ligand"],
        "-y",
        last_final_dcd,
    ]

    logger.info("Running mmpbsa.py with the following command:")
    logger.info(" ".join(command))

    try:
        subprocess.run(command, check=True)
        logger.info("mmpbsa.py ran successfully.")
    except subprocess.CalledProcessError as e:
        logger.error(f"mmpbsa.py failed with return code {e.returncode}")
        raise
    except FileNotFoundError:
        logger.error(" mmpbsa.py not found. Is it installed and in your PATH?")
        raise

# ------------------------------------------------------------------------------
# Main Function
# ------------------------------------------------------------------------------


def main(config) -> None:
    logger.info("========================================================")
    logger.info("MM/PBSA Calculation")
    logger.info("========================================================")

 
    create_mmpbsa_input_file(config)

    try:
        amber_files.export_prmtop(config)

        # Same race condition as the ante-MMPBSA.py -> MMPBSA.py gap below,
        # just one step earlier: export_prmtop() just wrote (and even
        # re-read once, inside validate_prmtop()) path_amber_solvated
        # WITHIN this same Python process. ante-MMPBSA.py launches as a
        # brand-new subprocess immediately afterward and tries to open that
        # same freshly-written file -- exactly the "new process opens a
        # file another process just modified" pattern Windows real-time AV
        # scanning commonly hooks, even though the original writer process
        # had no trouble with it.
        _wait_for_stable_files([config["path_amber_solvated"]])

        run_ante_mmpbsa(config)

        # Guard against the ante-MMPBSA.py -> MMPBSA.py race condition (see
        # _wait_for_stable_files docstring): don't launch MMPBSA.py the
        # instant ante-MMPBSA.py reports success -- confirm its three output
        # topology files are actually openable first.
        _wait_for_stable_files([
            config["path_amber_complex"],
            config["path_amber_receptor"],
            config["path_amber_ligand"],
        ])

        run_mmpbsa(config)
        clean_mmpbsa_files()
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise
    except TimeoutError as e:
        logger.error(f"Timed out waiting for ante-MMPBSA.py output: {e}")
        raise
    except PermissionError as e:
        logger.error(f"Permission error: {e}")
        raise
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise


if __name__ == "__main__":
    import argparse
    from MDwizard.utils.config import load_config

    parser = argparse.ArgumentParser(
        description="Run MM/PBSA calculation from a saved simulation_config.yaml."
    )
    parser.add_argument(
        "config_filepath",
        nargs="?",
        default=os.environ.get("MDwizard_CONFIG_PATH"),
        help=(
            "Path to simulation_config.yaml (as written by "
            "MDwizard.utils.config.create_config). Falls back to the "
            "MDwizard_CONFIG_PATH environment variable if not given."
        ),
    )
    args = parser.parse_args()

    if not args.config_filepath:
        logger.error(
            "No config file provided. Pass a path as an argument, e.g.\n"
            "  python run_mmpbsa.py path/to/simulation_config.yaml\n"
            "or set the MDwizard_CONFIG_PATH environment variable."
        )
        raise ValueError("No config file provided. Please provide a config file.")

    # *** FIXED: use MDwizard.utils.config.load_config() (consistent with the
    # rest of the pipeline) instead of a hardcoded path + manual
    # yaml.safe_load(). Also fixes main(config_filepath) -> main(config):
    # main() indexes into config as a dict (config["path_mmpbsa_in"], etc.),
    # so passing the raw path string here would have crashed immediately. ***
    config = load_config(args.config_filepath)
    main(config)
