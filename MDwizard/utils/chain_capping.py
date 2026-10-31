"""
chain_capping.py
-----------------
Cap a genuine chain break (a gap of missing residues you are deliberately
NOT filling in -- e.g. a long disordered loop) with neutral ACE/NME groups
instead of letting it become two artificial charged termini.

WHY THIS MATTERS:
    If a chain break is left as-is, every force-field template-matching
    step (PDBFixer, ForceField.createSystem) treats each side of the break
    as if it were the REAL end of the protein. That silently adds a
    protonated NH3+ on one side and a charged carboxylate (COO-/OXT) on
    the other -- a spurious +1/-1 charge pair and a chemically wrong
    dangling group sitting right in the middle of what should be a
    continuous backbone. This is exactly the kind of localized, artificial
    strain that can look fine after minimization and destabilize dynamics
    later.

    ACE (acetyl, CH3-C(=O)-) and NME (N-methylamide, -NH-CH3) are the
    standard neutral caps for this. Both already have templates in
    amber14-all.xml, so once correctly inserted as the literal first/last
    residue of a chain fragment, everything downstream (solvation,
    forcefield parameterization) treats them completely normally.

USAGE:
    from chain_capping import cap_c_terminus_nme, cap_n_terminus_ace

    # Cap the upstream fragment's C-terminus (residue BEFORE a gap you're
    # not filling in) with NME:
    topology, positions = cap_c_terminus_nme(topology, positions, residue)

    # Cap the downstream fragment's N-terminus (residue AFTER that gap)
    # with ACE:
    topology, positions = cap_n_terminus_ace(topology, positions, residue)

    Do this BEFORE calling fixer.addMissingHydrogens() / building the
    Modeller for solvation, so the cap is in place before any force-field
    template matching happens.

IMPORTANT: this only makes sense for a break you have decided NOT to fill
in with real residues. If the gap is short enough that
fixer.findMissingResidues() + fixer.addMissingAtoms() can reasonably model
it, do that instead -- capping throws away real backbone connectivity in
exchange for a numerically well-behaved (but biologically simplified) end.
"""

import numpy as np
from openmm.app import Topology, Element
from openmm import Vec3
from openmm.unit import nanometer, angstrom, degree, Quantity


# ----------------------------------------------------------------------
# Standard ideal peptide-bond internal coordinates (textbook values).
# Bond lengths in Angstrom, angles in degrees. omega=180 is the standard
# trans peptide bond conformation used for the vast majority of residues.
# ----------------------------------------------------------------------
C_N_BOND = 1.335       # peptide bond length, C(=O)-N
CA_C_BOND = 1.525       # Calpha-C
C_O_BOND = 1.229       # carbonyl C=O
C_CH3_BOND = 1.520      # carbonyl-C to methyl-C (ACE/NME methyl)
N_CH3_BOND = 1.449      # amide N to methyl-C (NME)
CA_N_C_ANGLE = 121.7    # CA-N-C(next) angle at the amide nitrogen
N_C_CA_ANGLE = 116.2    # N-C-CA angle (reverse direction, at carbonyl C)
O_C_N_ANGLE = 122.7     # O=C-N angle
CH3_C_N_ANGLE = 115.0   # CH3-C-N angle (ACE cap carbon)
C_N_CH3_ANGLE = 122.0   # C-N-CH3 angle (NME cap nitrogen)
OMEGA_TRANS = 180.0     # standard trans peptide dihedral


def _nerf_place(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                 bond_length: float, angle_deg: float, dihedral_deg: float) -> np.ndarray:
    """
    Natural Extension Reference Frame (NeRF): place a 4th point D such that
    the C-D bond has the given length, the B-C-D angle has the given value,
    and the A-B-C-D dihedral has the given value. Standard method for
    reconstructing atom positions from internal coordinates (bond/angle/
    torsion) -- this is the same technique used by protein-structure-
    building tools generally, not something specific to this codebase.
    All lengths in Angstrom (converted by the caller as needed), angles in
    degrees.
    """
    angle = np.radians(angle_deg)
    dihedral = np.radians(dihedral_deg)

    # Local frame at C: x along C<-B, z perpendicular to the A-B-C plane
    bc = c - b
    bc_norm = bc / np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc_norm)
    n_norm = n / np.linalg.norm(n)
    m = np.cross(n_norm, bc_norm)

    d_local = np.array([
        -bond_length * np.cos(angle),
        bond_length * np.sin(angle) * np.cos(dihedral),
        bond_length * np.sin(angle) * np.sin(dihedral),
    ])
    return c + d_local[0] * bc_norm + d_local[1] * m + d_local[2] * n_norm


def _atom_pos(positions, atom):
    """Position of an atom (from a Modeller/Topology positions list) as a
    plain numpy array in Angstrom."""
    p = positions[atom.index].value_in_unit(angstrom)
    return np.array([p.x, p.y, p.z])


def _rebuild_topology_with_insertion(topology, positions, target_residue,
                                       new_atoms_specs, new_bonds_within_cap,
                                       bond_to_target, insert_before: bool):
    """
    Build a brand-new Topology with the same chains/residues/atoms/bonds as
    `topology`, except with a new residue's atoms inserted immediately
    before (insert_before=True) or after (False) `target_residue` in its
    chain. OpenMM's residue-order-in-chain IS what force-field template
    matching uses to decide "is this the first/last residue of the chain"
    -- so the cap MUST be inserted at the right position, not just added
    anywhere and bonded up (that would leave the cap electrically/
    structurally correct but still template-matched as a stray floating
    residue rather than as the actual chain terminus).

    new_atoms_specs: list of (name, element_symbol, xyz_array_in_angstrom)
    new_bonds_within_cap: list of (i, j) index pairs into new_atoms_specs
    bond_to_target: name of the atom (in new_atoms_specs) that bonds to
                    target_residue's own capping-relevant atom (its N if
                    inserting an ACE before it, or its C if inserting an
                    NME after it) -- caller passes which target atom via
                    the wrapper functions below.
    """
    new_topology = Topology()
    new_positions = []
    atom_map = {}  # old atom -> new atom

    new_topology.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())

    for chain in topology.chains():
        new_chain = new_topology.addChain(chain.id)
        for residue in chain.residues():
            if residue == target_residue and insert_before:
                _add_cap_residue(new_topology, new_chain, new_atoms_specs,
                                  new_bonds_within_cap, new_positions, atom_map)
            new_residue = new_topology.addResidue(residue.name, new_chain, residue.id)
            for atom in residue.atoms():
                new_atom = new_topology.addAtom(atom.name, atom.element, new_residue, atom.id)
                atom_map[atom] = new_atom
                new_positions.append(positions[atom.index].value_in_unit(nanometer))
            if residue == target_residue and not insert_before:
                _add_cap_residue(new_topology, new_chain, new_atoms_specs,
                                  new_bonds_within_cap, new_positions, atom_map)

    for bond in topology.bonds():
        new_topology.addBond(atom_map[bond.atom1], atom_map[bond.atom2])

    # Bond the cap into the real chain
    target_atom = atom_map[bond_to_target]
    cap_bond_atom = atom_map["__CAP_LINK__"]
    new_topology.addBond(cap_bond_atom, target_atom)

    # Wrap as ONE Quantity (list of plain Vec3) -- this is what PDBFixer/
    # Modeller's internal code (e.g. addMissingHydrogens -> Modeller.
    # addHydrogens -> _CellList) actually expects. A plain Python list of
    # individually-unit-wrapped Vec3 elements looks superficially similar
    # but breaks unit arithmetic deep inside OpenMM (confirmed by testing
    # this end-to-end against a real PDBFixer instance -- it raised
    # "'float' object has no attribute 'value_in_unit'" inside
    # Modeller.addHydrogens without this fix).
    new_positions = Quantity(new_positions, nanometer)

    return new_topology, new_positions


def _add_cap_residue(new_topology, new_chain, new_atoms_specs, new_bonds_within_cap,
                      new_positions, atom_map):
    cap_name = new_atoms_specs[0][3]  # residue name, same for every spec tuple
    new_residue = new_topology.addResidue(cap_name, new_chain)
    local_atoms = []
    for name, element_symbol, xyz_angstrom, _resname, link_flag in new_atoms_specs:
        elem = Element.getBySymbol(element_symbol)
        new_atom = new_topology.addAtom(name, elem, new_residue)
        local_atoms.append(new_atom)
        new_positions.append(Vec3(*(xyz_angstrom * 0.1)))  # Angstrom -> nm, plain Vec3 (no unit attached here -- see caller)
        if link_flag:
            atom_map["__CAP_LINK__"] = new_atom
    for i, j in new_bonds_within_cap:
        new_topology.addBond(local_atoms[i], local_atoms[j])


def plan_and_apply_auto_caps(fixer, max_residues_to_fill: int = 3, logger=None):
    """
    Fully automatic version of the capping workflow: no per-residue config
    needed. Call this on a PDBFixer instance right after
    `fixer.findMissingResidues()` and BEFORE `fixer.findMissingAtoms()` /
    `fixer.addMissingAtoms()`.

    For every gap PDBFixer finds:
      - length <= max_residues_to_fill: left alone, so
        fixer.addMissingAtoms() fills it in with real residues as usual
        (unchanged default behavior for short, plausibly-modelable gaps).
      - length > max_residues_to_fill: removed from fixer.missingResidues
        (so addMissingAtoms() won't try to build a long, likely-badly-
        strained loop) and the flanking residue(s) are automatically
        capped with NME (before the gap) / ACE (after the gap) instead.
        A gap at the very start/end of a chain only has one flanking
        residue and gets exactly one cap, not two.

    Returns a callable: `apply_caps(fixer)` -- call this AFTER
    fixer.addMissingAtoms() (and BEFORE fixer.addMissingHydrogens()) to
    actually perform the capping. Two steps are needed because
    addMissingAtoms() can rebuild the topology internally, invalidating
    residue object references captured beforehand; residues to cap are
    re-located afterward by (chain id, residue id) -- stable string labels
    that survive the rebuild -- rather than by object identity or
    positional index (which is NOT guaranteed stable if any OTHER gap in
    the same chain got filled with real residues in between).
    """
    log = logger.info if logger else print
    pending = []  # (chain_id, resid_str, cap_type)

    for key, missing_names in list(fixer.missingResidues.items()):
        chain_idx, insert_idx = key
        gap_length = len(missing_names)
        if gap_length <= max_residues_to_fill:
            continue  # leave for normal addMissingAtoms() filling

        chain = list(fixer.topology.chains())[chain_idx]
        residues = list(chain.residues())
        before = residues[insert_idx - 1] if insert_idx > 0 else None
        after = residues[insert_idx] if insert_idx < len(residues) else None

        log(
            f"Gap of {gap_length} residue(s) in chain {chain.id} at position {insert_idx} "
            f"exceeds max_residues_to_fill={max_residues_to_fill} -- capping instead of "
            f"filling ({'NME on ' + before.id if before else 'no upstream residue (N-terminal gap)'}"
            f"{', ' if before and after else ''}"
            f"{'ACE on ' + after.id if after else 'no downstream residue (C-terminal gap)'})"
        )
        del fixer.missingResidues[key]
        if before is not None:
            pending.append((chain.id, before.id, "nme"))
        if after is not None:
            pending.append((chain.id, after.id, "ace"))

    def apply_caps(fixer):
        for chain_id, resid, cap_type in pending:
            target = None
            for chain in fixer.topology.chains():
                if chain.id != chain_id:
                    continue
                for residue in chain.residues():
                    if residue.id == resid:
                        target = residue
                        break
            if target is None:
                raise RuntimeError(
                    f"auto-cap: could not re-locate chain {chain_id} residue {resid} "
                    f"after addMissingAtoms() -- this should not happen for an "
                    f"unfilled gap's flanking residue; please report."
                )
            log(f"Capping chain {chain_id} residue {resid} with {cap_type.upper()}")
            if cap_type == "nme":
                fixer.topology, fixer.positions = cap_c_terminus_nme(
                    fixer.topology, fixer.positions, target
                )
            else:
                fixer.topology, fixer.positions = cap_n_terminus_ace(
                    fixer.topology, fixer.positions, target
                )

    return apply_caps


def cap_c_terminus_nme(topology, positions, residue):

    """
    Cap `residue` (the last modeled residue of an upstream fragment, right
    before a chain break you are NOT filling in) with a neutral NME
    (N-methylamide, -NH-CH3) group, instead of letting it become a charged
    C-terminal carboxylate.

    Requires `residue` to have N, CA, and C atoms present (an ordinary,
    otherwise-complete backbone) -- these define the local geometry frame
    used to place the cap.
    """
    atoms = {a.name: a for a in residue.atoms()}
    for needed in ("N", "CA", "C"):
        if needed not in atoms:
            raise ValueError(
                f"cap_c_terminus_nme: residue {residue.name}{residue.id} is missing "
                f"backbone atom '{needed}' -- cannot determine cap geometry. Run "
                f"fixer.addMissingAtoms() first so this residue's own backbone is complete."
            )

    N, CA, C = atoms["N"], atoms["CA"], atoms["C"]
    n_pos, ca_pos, c_pos = _atom_pos(positions, N), _atom_pos(positions, CA), _atom_pos(positions, C)

    cap_n_pos = _nerf_place(n_pos, ca_pos, c_pos, C_N_BOND, N_C_CA_ANGLE, OMEGA_TRANS)
    cap_ch3_pos = _nerf_place(ca_pos, c_pos, cap_n_pos, N_CH3_BOND, C_N_CH3_ANGLE, OMEGA_TRANS)

    specs = [
        ("N", "N", cap_n_pos, "NME", True),   # link atom -- bonds to residue's C
        ("C", "C", cap_ch3_pos, "NME", False),  # NME's methyl carbon (AMBER names it "C" in the NME template)
    ]
    return _rebuild_topology_with_insertion(
        topology, positions, residue, specs, new_bonds_within_cap=[(0, 1)],
        bond_to_target=C, insert_before=False,
    )


def cap_n_terminus_ace(topology, positions, residue):
    """
    Cap `residue` (the first modeled residue of a downstream fragment,
    right after a chain break you are NOT filling in) with a neutral ACE
    (acetyl, CH3-C(=O)-) group, instead of letting it become a charged
    N-terminal ammonium.

    Requires `residue` to have N, CA, and C atoms present.
    """
    atoms = {a.name: a for a in residue.atoms()}
    for needed in ("N", "CA", "C"):
        if needed not in atoms:
            raise ValueError(
                f"cap_n_terminus_ace: residue {residue.name}{residue.id} is missing "
                f"backbone atom '{needed}' -- cannot determine cap geometry. Run "
                f"fixer.addMissingAtoms() first so this residue's own backbone is complete."
            )

    N, CA, C = atoms["N"], atoms["CA"], atoms["C"]
    n_pos, ca_pos, c_pos = _atom_pos(positions, N), _atom_pos(positions, CA), _atom_pos(positions, C)

    cap_c_pos = _nerf_place(c_pos, ca_pos, n_pos, C_N_BOND, CA_N_C_ANGLE, OMEGA_TRANS)
    cap_o_pos = _nerf_place(ca_pos, n_pos, cap_c_pos, C_O_BOND, O_C_N_ANGLE, 0.0)
    cap_ch3_pos = _nerf_place(ca_pos, n_pos, cap_c_pos, C_CH3_BOND, CH3_C_N_ANGLE, 180.0)

    specs = [
        ("C", "C", cap_c_pos, "ACE", True),   # link atom -- bonds to residue's N
        ("O", "O", cap_o_pos, "ACE", False),
        ("CH3", "C", cap_ch3_pos, "ACE", False),
    ]
    return _rebuild_topology_with_insertion(
        topology, positions, residue, specs,
        new_bonds_within_cap=[(0, 1), (0, 2)],
        bond_to_target=N, insert_before=True,
    )
