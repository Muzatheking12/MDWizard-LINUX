"""
MDwizard/utils/cofactor_util.py

Utilities for loading user-supplied cofactor SDFs (e.g. FAD, FMN) so they
can be parameterized alongside the docking ligand.

WHY THIS EXISTS:
    Cofactors like FAD/FMN have no template in standard protein force
    fields (amber14, charmm36, ...), so they need to be pulled out of the
    protein PDB before solvation and parameterized separately (SMIRNOFF),
    the same way the docking ligand is handled.

HOW COFACTORS ARE LOADED (no SMILES, no auto-downloaded reference, no
RDKit bond-order guessing):
    You provide your own correctly-bonded SDF for each cofactor (with 3D
    coordinates placed wherever you want it in the system -- typically
    matching its crystal pose) via:

        config["cofactor_sdfs"] = {
            "FAD": "/path/to/fad.sdf",
            "FMN": "/path/to/fmn.sdf",
        }

    Both `run_solvation.py` (to know which residue names to strip out of
    the protein before solvation) and `run_forcefield_parameterization.py`
    (to load + parameterize each cofactor) read from this same dict, so
    there's one single source of truth and nothing to keep in sync.

*** MODIFIED: cofactors get their OWN charge-assignment method, separate
    from ligand_util.prepare_ligand_from_sdf() ***

WHY THIS CHANGED:
    ligand_util.prepare_ligand_from_sdf() calls
    `molecule.assign_partial_charges("am1bcc")`, which runs a real
    semiempirical QM calculation (via AmberTools' sqm). That scales badly
    with molecule size: fine for a typical few-dozen-atom docking ligand,
    but FAD is ~86 heavy+H atoms with a long flexible tail, and AM1-BCC on
    something that size can take a very long time (confirmed in practice:
    the pipeline hung at exactly this step for FAD).

    Cofactors now go through `prepare_cofactor_molecule()` below, with a
    configurable `charge_method` (default: "gasteiger" -- fast, empirical,
    no QM step, available with RDKit alone). If you want AM1-BCC-quality
    charges without the slowdown, install `openff-nagl` +
    `openff-nagl-models` and pass charge_method="nagl" (NAGL is a graph
    neural net trained to reproduce AM1-BCC-ELF10 charges, and unlike sqm
    its runtime doesn't blow up with molecule size). Note that NAGL's
    toolkit wrapper doesn't accept a plain method name -- it needs the
    actual path to a .pt model file -- so "nagl" (along with the aliases
    "am1bccelf10"/"am1bcc-nagl") is resolved internally via
    `_resolve_charge_method()` to the pinned "openff-gnn-am1bcc-1.0.0.pt"
    model's path using `openff.nagl_models.validate_nagl_model_path()`
    (falling back to `get_models_by_type()` if that exact file isn't
    present). You can still pass charge_method="am1bcc" if you're willing
    to wait for QM-quality charges on a big cofactor.
"""

import os
import logging
import time

from openff.toolkit import Molecule

logger = logging.getLogger(__name__)


_FAST_METHODS = {"gasteiger", "nagl"}

# NAGL's toolkit wrapper doesn't take a plain method name like "am1bcc" --
# it expects the actual filesystem path to a PyTorch model (.pt) file. So
# "nagl" is treated as an alias here and resolved via openff-nagl-models'
# own lookup helper (get_nagl_model_path) rather than the caller needing to
# know the underlying model name ("openff-gnn-am1bcc") or its .pt path.
_NAGL_ALIASES = {"nagl", "am1bccelf10", "am1bcc-nagl"}
_NAGL_MODEL_TYPE = "am1bcc"
# Pinned explicitly for reproducibility -- without this, we'd fall back to
# "latest available" which could silently change (and change your assigned
# charges) after a future openff-nagl-models package update. Confirmed
# present on disk as openff-gnn-am1bcc-1.0.0.pt (the final stable release;
# the .0.0.1-alpha/rc files are pre-releases and should not be used).
_NAGL_MODEL_FILENAME = "openff-gnn-am1bcc-1.0.0.pt"


def _resolve_charge_method(charge_method: str) -> str:
    """
    Translate a friendly charge_method name into whatever
    Molecule.assign_partial_charges() actually needs.

    NAGL requires a real path to a .pt model file, not a bare string like
    "am1bcc" -- so any of _NAGL_ALIASES gets resolved to that path via
    openff.nagl_models.validate_nagl_model_path(), pinned to the exact
    filename in _NAGL_MODEL_FILENAME for reproducibility. If that exact
    file isn't present (e.g. a different openff-nagl-models version is
    installed), we fall back to the latest production (non-prerelease)
    model of the same type via get_models_by_type(), with a warning.
    Everything else (e.g. "gasteiger", "am1bcc") is passed through
    unchanged to the RDKit/AmberTools toolkit wrappers, which do accept
    plain method names.
    """
    if charge_method not in _NAGL_ALIASES:
        return charge_method

    try:
        from openff.nagl_models import validate_nagl_model_path
    except ImportError as e:
        raise RuntimeError(
            f"charge_method='{charge_method}' requires the openff-nagl and "
            f"openff-nagl-models packages to be installed."
        ) from e

    try:
        model_path = str(validate_nagl_model_path(_NAGL_MODEL_FILENAME))
    except FileNotFoundError:
        logger.warning(
            f"Pinned NAGL model '{_NAGL_MODEL_FILENAME}' not found on this "
            f"install; falling back to the latest available production "
            f"'{_NAGL_MODEL_TYPE}' model instead. Charges may differ "
            f"slightly from the pinned version."
        )
        from openff.nagl_models.openff_nagl_models import get_models_by_type

        candidates = get_models_by_type(_NAGL_MODEL_TYPE, production_only=True)
        if not candidates:
            raise RuntimeError(
                f"No production NAGL models of type '{_NAGL_MODEL_TYPE}' "
                f"are available on this install."
            )
        model_path = str(candidates[-1])  # sorted earliest -> latest

    logger.info(f"Resolved charge_method '{charge_method}' -> NAGL model '{model_path}'")
    return model_path


def prepare_cofactor_molecule(sdf_path: str, charge_method: str = "gasteiger") -> Molecule:
    """
    Load a single cofactor SDF and assign partial charges.

    Args:
        sdf_path: path to a correctly-bonded SDF (real 3D coordinates,
            proper bond orders/formal charges -- see fix_cofactor_sdf.py
            if you need to produce one from a naive PDB->SDF conversion).
        charge_method: passed to `Molecule.assign_partial_charges()`
            (after resolution -- see `_resolve_charge_method()`).
            - "gasteiger" (default): fast, empirical, no QM, available with
              RDKit alone. Lower accuracy than AM1-BCC.
            - "nagl" (recommended alias -- also accepts "am1bccelf10" /
              "am1bcc-nagl"): ML-based, AM1-BCC-ELF10 quality, fast
              regardless of molecule size -- requires `openff-nagl` +
              `openff-nagl-models` installed. Internally resolved to the
              actual `.pt` model file path NAGL's toolkit wrapper expects
              (it does NOT accept a bare method name like "am1bcc").
            - "am1bcc": true semiempirical QM via AmberTools' sqm. Accurate
              but can be very slow for large cofactors like FAD -- this is
              what caused the original hang.

    Returns:
        openff.toolkit.Molecule with partial charges assigned.
    """
    if not os.path.exists(sdf_path):
        raise FileNotFoundError(f"Cofactor SDF not found: {sdf_path}")

    mol = Molecule.from_file(sdf_path, allow_undefined_stereo=True)
    if isinstance(mol, list):  # some loaders return a list even for one molecule
        mol = mol[0]

    if not mol.conformers or len(mol.conformers) == 0:
        raise ValueError(
            f"Cofactor SDF at '{sdf_path}' does not contain valid 3D coordinates! "
            f"Please supply an SDF with 3D structural coordinates."
        )
    if charge_method not in _FAST_METHODS:
        logger.warning(
            f"Assigning cofactor charges via '{charge_method}' for {sdf_path} -- "
            f"this is NOT one of the fast methods ({sorted(_FAST_METHODS)}) and may "
            f"take a long time for a large cofactor. Consider 'gasteiger' (fast, "
            f"lower accuracy) or 'nagl' for fast AM1-BCC-quality charges."
        )

    resolved_method = _resolve_charge_method(charge_method)

    try:
        t = time.perf_counter()
        logger.info(f"Assigning {charge_method} charges...")
        mol.assign_partial_charges(resolved_method)
        logger.info(f"Charge assignment took {time.perf_counter()-t:.2f} s")
    except Exception as e:
        raise RuntimeError(
            f"Partial charge assignment ('{charge_method}' -> '{resolved_method}') "
            f"failed for {sdf_path}"
        ) from e

    logger.info(
        f"Loaded cofactor from {sdf_path}: {mol.n_atoms} atoms, "
        f"net charge = {mol.total_charge}, charge method = {charge_method}"
    )
    return mol


def load_cofactor_molecules(cofactor_sdfs: dict, charge_method: str = "gasteiger") -> dict:
    """
    Load every configured cofactor SDF.

    Args:
        cofactor_sdfs: dict mapping resname -> path to a correctly-bonded
            SDF file for that cofactor, e.g. {"FAD": "/path/to/fad.sdf"}.
        charge_method: see `prepare_cofactor_molecule()`. Defaults to the
            fast "gasteiger" method since cofactors can be large enough
            that AM1-BCC becomes impractically slow.

    Returns:
        dict mapping resname -> openff.toolkit.Molecule
    """
    molecules = {}
    for resname, sdf_path in (cofactor_sdfs or {}).items():
        logger.info(f"Loading cofactor {resname} from {sdf_path} (charge_method={charge_method})")
        molecules[resname] = prepare_cofactor_molecule(sdf_path, charge_method=charge_method)

    return molecules
