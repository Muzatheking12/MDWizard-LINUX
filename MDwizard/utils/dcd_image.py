# Create trajectory image
import mdtraj as md
from mdtraj.formats import DCDTrajectoryFile
import os
import time


def _peek_dcd_n_atoms(trajectory_input: str) -> int:
    """
    Cheaply read the atom count actually stored in a DCD file, without
    loading the whole trajectory. Reads just the header + first frame
    (read(n_frames=1)) rather than every frame -- for a multi-GB
    trajectory, that's the difference between an instant check and
    loading gigabytes of data just to find out the topology doesn't match.
    """
    with DCDTrajectoryFile(trajectory_input) as f:
        xyz, cell_lengths, cell_angles = f.read(n_frames=1)
    return xyz.shape[1]


def image_molecules(trajectory_input, topology_input, image_output, fraction_of_frames=1.0):
    print("load traj")
    print("Loading:", trajectory_input)
    print("Exists:", os.path.exists(trajectory_input))
    print("Size:", os.path.getsize(trajectory_input))

    # --- NEW: fail fast with a clear, actionable message instead of
    # letting mdtraj.load_dcd() load the ENTIRE (potentially multi-GB)
    # trajectory only to raise a bare "xyz must be shape (Any, N, 3)"
    # ValueError at the very end. A topology/trajectory atom-count mismatch
    # almost always means topology_input is STALE -- e.g. left over from
    # an earlier run_forcefield_parameterization.py pass that happened to
    # keep a different number of waters after clash cleanup than the run
    # that actually produced this trajectory (water count here is NOT
    # fixed -- remove_clashing_solvent/remove_self_clashing_waters can
    # legitimately remove a different number of waters between separate
    # runs on the same inputs). Re-running just run_simulation.py without
    # first re-running solvation/parameterization/minimization is the most
    # likely way to hit this. ---
    traj_n_atoms = _peek_dcd_n_atoms(trajectory_input)
    top = md.load_topology(topology_input) if isinstance(topology_input, str) else topology_input
    top_n_atoms = top.n_atoms if hasattr(top, "n_atoms") else top.getNumAtoms()

    if traj_n_atoms != top_n_atoms:
        raise ValueError(
            f"Atom count mismatch between trajectory and topology -- cannot image this "
            f"trajectory.\n"
            f"  Trajectory ({trajectory_input}): {traj_n_atoms} atoms\n"
            f"  Topology   ({topology_input}): {top_n_atoms} atoms\n"
            f"  Difference: {abs(traj_n_atoms - top_n_atoms)} atom(s) "
            f"({abs(traj_n_atoms - top_n_atoms) // 3} water molecule(s) if the "
            f"difference is a multiple of 3)\n"
            f"This almost always means topology_input is STALE -- left over from a "
            f"different run_forcefield_parameterization.py pass than the one that "
            f"produced this trajectory (water count after clash cleanup is not fixed "
            f"between runs). Re-run solvation -> parameterization -> minimization "
            f"before production if you haven't already for this trajectory, or point "
            f"topology_input at the topology file that was actually used to build the "
            f"System this trajectory was simulated with."
        )

    traj = md.load_dcd(trajectory_input, top=topology_input)
    # Slice the trajectory to take only X% of frames. Optional.
    subset = traj[:int(traj.n_frames * fraction_of_frames)]

    print("Start creating image")

    time.sleep(5)
    try:
        subset.image_molecules(inplace=True)  # This re-wraps or images the molecules
    except Exception as e:
        print(e)

    try:
        subset.save_dcd(image_output)  # Save the processed trajectory
        print(f"Done! File saved to {image_output}")
    except Exception as e:
        print(e)
