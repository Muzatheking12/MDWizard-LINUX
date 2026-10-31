import os
import tempfile


def remove_pdb_conect_and_rename_chain(pdb_file):
    """
    Remove CONECT records from a PDB file in-place.

    *** Renaming logic removed ***: run_forcefield_parameterization.py now
    explicitly renames the ligand's residue to "LIG" (and cofactors to
    "UNK") directly on the OpenMM Topology object it pickles, which
    run_energy_minimization.py reuses to write path_emin_structure -- so
    the ligand should already be "LIG" in that PDB by the time this runs.

    Keeping the old "promote first UNK to LIG" logic here would now be
    actively wrong in the cofactor case: since the ligand is no longer
    "UNK" by this point, that logic would instead match and mislabel the
    FIRST COFACTOR it finds as "LIG" (harmless for MM/PBSA specifically,
    since that reads residue names from the pickled Topology directly, not
    this PDB -- but a confusing wrong label for anyone inspecting this file
    in PyMOL/VMD/etc.).

    If you actually still need the ligand named "LIG" in some PDB file
    that DOESN'T go through run_forcefield_parameterization.py's renamed
    Topology, use remove_pdb_conect_and_rename_chain (targeting a specific
    chain ID, not "first UNK found") instead of reviving this logic.
    """
    temp_fd, temp_path = tempfile.mkstemp(
        dir=os.path.dirname(pdb_file),
        suffix=".tmp"
    )

    # Close the handle created by mkstemp()
    os.close(temp_fd)

    try:
        with open(pdb_file, "r") as infile, open(temp_path, "w") as outfile:
            for line in infile:
                if not line.startswith("CONECT"):
                    outfile.write(line)

        # Replace original file
        os.replace(temp_path, pdb_file)

    finally:
        # Cleanup temporary file if it still exists
        if os.path.exists(temp_path):
            os.remove(temp_path)