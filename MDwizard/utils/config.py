# In your package (e.g., src/easy_md/config.py)
import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional

# Default configuration values - using prefixes for grouping
DEFAULT_CONFIG = {
    # Paths
    "path_base": "",  # Will be set in create_config
    "path_protein": "",  # Will be set in create_config
    "path_ligand": "",  # Will be set in create_config
    "path_protein_solvated": "",  # Will be set in create_config
    "path_openff_topology": "",  # Will be set in create_config
    "path_openff_interchange": "",  # Will be set in create_config
    "path_openmm_topology": "",  # Will be set in create_config
    "path_openmm_system": "",  # Will be set in create_config
    # Only written when export_prmtop/mmpbsa is True: a second System with
    # REAL bond force constants even for constrained bonds (X-H, rigid
    # water), instead of a placeholder -- see run_forcefield_parameterization.py
    # and amber_files.py for why the main path_openmm_system isn't suitable
    # for direct AMBER export as-is.
    "path_openmm_system_amber_export": "",  # Will be set in create_config
    "path_emin_structure": "",  # Will be set in create_config
    "path_emin_state": "",  # Will be set in create_config
    "path_md_log": "",  # Will be set in create_config
    "path_md_trajectory": "",  # Will be set in create_config
    "path_md_checkpoint": "",  # Will be set in create_config
    "path_md_state": "",  # Will be set in create_config
    "path_md_image": "",
    "path_rmsd_output": "",  # Will be set in create_config
    "path_rmsd_ligand_output": "",  # Will be set in create_config
    "path_rmsf_output": "",  # Will be set in create_config
    "path_rmsd_output_text": "",  # Will be set in create_config
    "path_rmsd_ligand_output_text": "",  # Will be set in create_config
    "path_rmsf_output_text": "",  # Will be set in create_config
    "path_rmsd_rmsf_html": "",  # Will be set in create_config
    "path_amber_solvated": "",  # Will be set in create_config
    "path_amber_receptor": "",  # Will be set in create_config
    "path_amber_ligand": "",  # Will be set in create_config
    "path_amber_complex": "",  # Will be set in create_config
    "path_mmpbsa_in": "",  # Will be set in create_config
    "path_mmpbsa_results": "",  # Will be set in create_config
    "path_molviewer_html": "",  # Will be set in create_config

    # Cofactors (e.g. FAD, FMN): dict mapping residue name -> path to a
    # correctly-bonded SDF for that cofactor. Residues whose name matches a
    # key here are stripped out of the protein before solvation
    # (run_solvation.py) and re-added + parameterized via SMIRNOFF, loaded
    # the same way as the docking ligand (run_forcefield_parameterization.py).
    # Example: {"FAD": "/path/to/fad.sdf", "FMN": "/path/to/fmn.sdf"}
    "cofactor_sdfs": {},
    # Charge method for cofactors (separate from the ligand's, which uses
    # AM1-BCC). Default "gasteiger" is fast regardless of cofactor size --
    # AM1-BCC via AmberTools' sqm can be impractically slow for a large
    # cofactor like FAD. Set to an installed NAGL model's charge method name
    # for AM1-BCC-quality charges without the slowdown, or "am1bcc" if you
    # want true QM charges and are willing to wait.
    "cofactor_charge_method": "gasteiger",

    # Forcefields
    "ff_small_molecule_openff": "openff-2.0.0.offxml",
    "ff_protein_openff": "ff14sb_off_impropers_0.0.3.offxml",
    "ff_protein": "amber14-all.xml",
    "ff_water": "amber14/tip3pfb.xml",
    "emin_max_force_kj_mol_nm": 50000,
    "emin_max_energy_kj_mol": 100000,
    # Integrator
    "integrator_temperature": 300.0,
    "integrator_friction": 1.0,
    "integrator_timestep": 0.002,

    # Solvation
    "solv_box_buffer": 2.5, # angstroms
    "solv_ionic_strength": 0.15, # molar
    "solv_positive_ion": "Na+", # the type of positive ion to add. Allowed values are 'Cs+', 'K+', 'Li+', 'Na+', and 'Rb+'
    "solv_negative_ion": "Cl-", # the type of negative ion to add. Allowed values are 'Cl-', 'Br-', 'F-', and 'I-'. Be aware that not all force fields support all ion types.
    "solv_model": "tip3p", # Supported values are 'tip3p', 'spce', 'tip4pew', and 'tip5p'.
    "solv_pH": 7.0, # pH of the solvent
    # Periodic box shape (see run_solvation.py for how each is built).
    # Allowed values:
    #   'cubic'                - single length (max bounding-box dim + buffer) on all axes
    #   'orthorhombic'         - independent x/y/z lengths (bounding box + buffer per axis)
    #   'truncated_octahedron' - space-filling triclinic shape, ~29% less volume than cubic
    #   'rhombic_dodecahedron' - space-filling triclinic shape, ~25% less volume than cubic
    #   'triclinic'            - general triclinic box using the angles below
    "solv_box_shape": "cubic",
    # Crystallographic angles (degrees), only used when solv_box_shape == 'triclinic'.
    # alpha = angle between b & c edges, beta = angle between a & c, gamma = angle between a & b.
    # 90/90/90 is equivalent to the orthorhombic box.
    "solv_triclinic_alpha": 90.0,
    "solv_triclinic_beta": 90.0,
    "solv_triclinic_gamma": 90.0,
    
    # MD Simulation
    "md_steps": 1000,
    "md_save_interval": 10,
    "md_pressure": 1.0,
    "md_anisotropic": False,
    "md_barostat_freq": 25,
    "md_harmonic_restraint": False,
    "md_load_state": True,
    "md_restrained_residues": [],
    "md_npt": False,
    
    # Monitor
    "monitor_window": 10,
    "monitor_temp_threshold": 2.0,
    "monitor_energy_threshold": 100.0,
        
    # Platform
    "platform_name": "CPU",
    "platform_precision": "mixed",
    
    # Analysis - RMSD
    "rmsd_selection": "protein and name CA",
    "rmsd_ligand_selection": "resname UNK",
    
    # Analysis - RMSF
    "rmsf_selection": "protein and name CA",
    
    # Energy minimization
    "emin_tolerance": "5 * kilojoule_per_mole / nanometer",
    "emin_heating_step": 300,
    "emin_target_temp": 300,
    "emin_heating_interval": 1,
    "emin_steps": 10,

    # MMPBSA
    "mmpbsa": False,
    # Which trajectory frames MMPBSA.py/cpptraj actually process (see
    # run_mmpbsa.py's create_mmpbsa_input_file / make_trajs.py's
    # Trajectory.Setup). interval=10 with endframe=100 means: take every
    # 10th frame up to frame 100 (10 frames total, unless capped earlier by
    # the trajectory's own length).
    "mmpbsa_startframe": 1,
    "mmpbsa_endframe": 100,
    "mmpbsa_interval": 10,

    # Amber Files
    "export_prmtop": False,
}

def create_config(
    protein_file: Optional[Path] = None,
    ligand_file: Optional[Path] = None,
    project_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    config_dir: Optional[Path] = None,
    md_dir: Optional[Path] = None,
    mmpbsa_dir: Optional[Path] = None,
    amber_dir: Optional[Path] = None,
    analysis_dir: Optional[Path] = None,
    prep_dir: Optional[Path] = None,
    emin_dir: Optional[Path] = None,
    save_config_as: str = "simulation_config.yaml",
    **params
) -> Dict[str, Any]:
    """Create a simulation configuration with user-provided settings.

    Args:
        protein_file (str): Path to protein PDB file
        ligand_file (str, optional): Path to ligand file
        project_dir (str, optional): Main project directory. If None, uses protein file directory
        output_dir (str, optional): Output directory. If None, creates 'output' in project_dir
        config_dir (str, optional): Directory to save config file. If None, saves in project_dir
        save_config_as (str, optional): Name of config file. Defaults to "simulation_config.yaml"
        **params: Override any default settings using the following parameters:

            Cofactors:
                cofactor_sdfs (dict): Maps residue name -> path to a
                    correctly-bonded SDF for that cofactor (e.g. FAD, FMN).
                    Those residues are stripped out of the protein before
                    solvation and re-added + parameterized via SMIRNOFF the
                    same way the docking ligand is, using the SDF you
                    provide (bonds/charges/coordinates used as-is -- no
                    SMILES, no auto-downloaded reference structure).
                    Default: {}
                    Example: {"FAD": "/path/to/fad.sdf"}
                cofactor_charge_method (str): Partial charge method for
                    cofactors specifically (kept separate from the
                    ligand's AM1-BCC, since AM1-BCC can be impractically
                    slow for a large cofactor). Default: "gasteiger"

            Forcefields:
                ff_small_molecule_openff (str): Forcefield for small molecules. Default: "openff-2.0.0.offxml"
                ff_protein_openff (str): Forcefield for protein. Default: "ff14sb_off_impropers_0.0.3.offxml"
                ff_protein (str): Forcefield for protein. Default: "amber14-all.xml"
                ff_water (str): Forcefield for water. Default: "amber14/tip3pfb.xml"

            Integrator Settings:
                integrator_temperature (float): Temperature in Kelvin. Default: 300.0
                integrator_friction (float): Friction coefficient in ps^-1. Default: 1.0
                integrator_timestep (float): Time step in ps. Default: 0.002

            Solvation Settings:
                solv_box_buffer (float): Buffer size in angstroms. Default: 2.5
                solv_ionic_strength (float): Ionic strength in molar. Default: 0.15
                solv_positive_ion (str): Type of positive ion. Default: "Na+"
                                       Allowed: ['Cs+', 'K+', 'Li+', 'Na+', 'Rb+']
                solv_negative_ion (str): Type of negative ion. Default: "Cl-"
                                       Allowed: ['Cl-', 'Br-', 'F-', 'I-']
                solv_model (str): Water model. Default: "tip3p"
                                Allowed: ['tip3p', 'spce', 'tip4pew', 'tip5p']
                solv_pH (float): pH of the solvent. Default: 7.0
                solv_box_shape (str): Periodic box shape. Default: "orthorhombic"
                                Allowed: ['cubic', 'orthorhombic',
                                'truncated_octahedron', 'rhombic_dodecahedron',
                                'triclinic']
                solv_triclinic_alpha (float): Angle (degrees) between the b & c
                                box edges. Only used when solv_box_shape ==
                                'triclinic'. Default: 90.0
                solv_triclinic_beta (float): Angle (degrees) between the a & c
                                box edges. Only used when solv_box_shape ==
                                'triclinic'. Default: 90.0
                solv_triclinic_gamma (float): Angle (degrees) between the a & b
                                box edges. Only used when solv_box_shape ==
                                'triclinic'. Default: 90.0

            MD Simulation Settings:
                md_steps (int): Total simulation steps. Default: 1000
                md_save_interval (int): Save interval for trajectory. Default: 10
                md_pressure (float): Pressure in atmospheres. Default: 1.0
                md_anisotropic (bool): Use anisotropic pressure. Default: False
                md_barostat_freq (int): Barostat frequency. Default: 25
                md_harmonic_restraint (bool): Use harmonic restraints. Default: True
                md_load_state (bool): Load previous state if available. Default: True
                md_restrained_residues (list): List of residues to restrain. Default: []
                md_npt (bool): Use NPT ensemble. Default: False

            Monitoring Settings:
                monitor_window (int): Window size for monitoring. Default: 10
                monitor_temp_threshold (float): Temperature threshold. Default: 2.0
                monitor_energy_threshold (float): Energy threshold. Default: 100.0

            Platform Settings:
                platform_name (str): Platform for computation. Default: "CPU"
                                   Allowed: ['CPU', 'CUDA']
                platform_precision (str): Precision mode. Default: "mixed"
                                        Allowed: ['single', 'mixed', 'double']

            Analysis Settings:
                rmsd_selection (str): Atom selection for RMSD. Default: "protein and name CA"
                rmsd_ligand_selection (str): Atom selection for ligand RMSD. Default: "resname UNK"
                rmsf_selection (str): Atom selection for RMSF. Default: "protein and name CA"

            Energy Minimization Settings:
                emin_tolerance (str): Energy minimization tolerance. 
                                    Default: "5 * kilojoule_per_mole / nanometer"
                emin_heating_step (int): Heating step size. Default: 300
                emin_target_temp (float): Target temperature. Default: 300
                emin_heating_interval (int): Steps per heating interval. Default: 1
                emin_steps (int): Total minimization steps. Default: 10

            MMPBSA Settings:
                mmpbsa (bool): Run MM/PBSA after the simulation. Default: False
                mmpbsa_startframe (int): First trajectory frame to process
                                    (1-indexed). Default: 1
                mmpbsa_endframe (int): Last trajectory frame to process.
                                    Default: 100
                mmpbsa_interval (int): Only process every Nth frame between
                                    start/end. Default: 10

    Returns:
        Dict[str, Any]: Complete simulation configuration

    Example:
        >>> config = create_config(
        ...     protein_file="protein.pdb",
        ...     ligand_file="ligand.mol2",
        ...     platform_name="CUDA",
        ...     integrator_temperature=310.0,
        ...     cofactor_sdfs={"FAD": "structures/fad.sdf"},
        ... )
    """
    # Convert paths to absolute paths
    project_dir = Path(project_dir).absolute() if project_dir else None
    if protein_file:
        protein_file = Path(protein_file).absolute()

    # set project_dir to the parent directory of protein_file if not provided, else cwd
    if not project_dir:
        if protein_file:
            project_dir = Path(protein_file).parent.absolute()
        else:
            project_dir = Path.cwd().absolute()  # fallback to current working directory

    project_root = Path(__file__).parent.parent.parent.parent.absolute()
    log_dir = project_root / "logs"
    
    if ligand_file:
        ligand_file = Path(ligand_file).absolute()
    
    # Set up directories [project_dir is guaranteed to be set by now]
    config_dir = Path(config_dir).absolute() if config_dir else project_dir / "config"
    output_dir = Path(output_dir).absolute() if output_dir else project_dir / "output"
    md_dir = Path(md_dir).absolute() if md_dir else project_dir / "output/md"
    mmpbsa_dir = Path(mmpbsa_dir).absolute() if mmpbsa_dir else project_dir / "output/mmpbsa"
    amber_dir = Path(amber_dir).absolute() if amber_dir else project_dir / "output/amber"
    analysis_dir = Path(analysis_dir).absolute() if analysis_dir else project_dir / "output/analysis"
    prep_dir = Path(prep_dir).absolute() if prep_dir else project_dir / "output/prep"
    emin_dir = Path(emin_dir).absolute() if emin_dir else project_dir / "output/emin"
    
    # Validate paths
    assert protein_file is not None
    if not protein_file.exists():
        print(f"Protein file not found: {protein_file}. Upload protein file to folder")
    if ligand_file and not ligand_file.exists():
        print(f"Ligand file not found: {ligand_file}. Upload ligand file to folder")

    # Create directories
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)
    os.makedirs(md_dir, exist_ok=True)
    os.makedirs(mmpbsa_dir, exist_ok=True)
    os.makedirs(amber_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(prep_dir, exist_ok=True)
    os.makedirs(emin_dir, exist_ok=True)
    os.makedirs(analysis_dir, exist_ok=True)

    # Start with default configuration
    config = DEFAULT_CONFIG.copy()
    
    # Update with user parameters
    for param, value in params.items():
        if param in config:
            config[param] = value
        else:
            raise ValueError(f"Unknown parameter: {param}")

    # Validate cofactor SDF paths (resolve to absolute paths, warn if missing)
    if config.get("cofactor_sdfs"):
        resolved_cofactor_sdfs = {}
        for resname, sdf_path in config["cofactor_sdfs"].items():
            abs_path = Path(sdf_path).absolute()
            if not abs_path.exists():
                print(f"Cofactor SDF not found for '{resname}': {abs_path}. Upload it to folder")
            resolved_cofactor_sdfs[resname] = str(abs_path)
        config["cofactor_sdfs"] = resolved_cofactor_sdfs

    # Set up paths
    config.update({
        "path_base": str(project_dir),
        "path_protein": str(protein_file),
        "path_ligand": str(ligand_file) if ligand_file else "",
        "path_protein_solvated": str(prep_dir/ "system_solvated.pdb"),
        "path_openff_topology": str(prep_dir / "openff_topology.json"),
        "path_openff_interchange": str(prep_dir / "openff_interchange.pdb"),
        "path_openmm_topology": str(prep_dir / "openmm_topology.pkl"),
        "path_openmm_system": str(prep_dir / "openmm_system.xml"),
        "path_openmm_system_amber_export": str(prep_dir / "openmm_system_amber_export.xml"),
        "path_emin_structure": str(emin_dir / "emin.pdb"),
        "path_emin_state": str(emin_dir / "emin.xml"),
        "path_md_log": str(md_dir / "md_id_0.log"),
        "path_md_trajectory": str(md_dir / "md_raw_trajectory_id_0.dcd"),
        "path_md_image": str(md_dir / "md_final_trajectory_id_0.dcd"),
        "path_md_checkpoint": str(md_dir / "md_checkpoint_id_0.chk"),
        "path_md_state": str(md_dir / "md_state_id_0.xml"),
        "path_rmsd_output": str(analysis_dir / "analysis_rmsd.pkl"),
        "path_rmsd_ligand_output": str(analysis_dir / "analysis_rmsd_ligand.pkl"),
        "path_rmsf_output": str(analysis_dir / "analysis_rmsf.log"),
        "path_rmsd_output_text": str(analysis_dir / "analysis_rmsd.txt"),
        "path_rmsd_ligand_output_text": str(analysis_dir / "analysis_rmsd_ligand.txt"),
        "path_rmsf_output_text": str(analysis_dir / "analysis_rmsf.txt"),
        "path_amber_solvated": str(amber_dir / "amber_complex_solvated.prmtop"),
        "path_amber_receptor": str(amber_dir / "amber_receptor.prmtop"),
        "path_amber_ligand": str(amber_dir / "amber_ligand.prmtop"),
        "path_amber_complex": str(amber_dir / "amber_complex.prmtop"),
        "path_mmpbsa_in": str(mmpbsa_dir / "mmpbsa.in"),
        "path_mmpbsa_results": str(mmpbsa_dir / "FINAL_RESULTS_MMPBSA.dat"),
        "path_rmsd_rmsf_html": str(analysis_dir / "rmsd_rmsf_analysis.html"),
        "path_molviewer_html": str(analysis_dir / "molecule_viewer.html")
    })

    # Save configuration
    config_path = config_dir / save_config_as
    print(f"Saving configuration to: {config_path}")
    
    # Sort keys by prefix for better readability in YAML
    sorted_config = dict(sorted(config.items()))
    
    with open(config_path, 'w') as f:
        yaml.dump(sorted_config, f, default_flow_style=False, sort_keys=False)
    
    # Display the configuration
    print_config(config)
    
    return config

def load_config(config_file: str, print: bool = True) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_file (str): Path to the YAML configuration file
        print (bool): Whether to print the configuration
        
    Returns:
        dict: Configuration dictionary with flat structure
    """
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    if print:
        print_config(config)
        
    return config

def print_config(config: Dict[str, Any]):
    """Print all configuration settings in a readable format.
    
    Args:
        config (dict): Configuration dictionary with flat structure using prefixes
    """
    print("\n=== Simulation Configuration ===\n")
    
    # Group parameters by prefix
    current_prefix = None
    for key in sorted(config.keys()):
        # Get prefix (everything up to first underscore)
        prefix = key.split('_')[0]
        
        # Print section header when prefix changes
        if prefix != current_prefix:
            print(f"\n{prefix.upper()}:")
            current_prefix = prefix
        
        # Get the value and format it
        value = config[key]
        if isinstance(value, (list, tuple)):
            if not value:
                print(f"  {key}: []")
            else:
                print(f"  {key}:")
                for item in value:
                    print(f"    - {item}")
        else:
            print(f"  {key}: {value}")
    
    print()


# Example usage:
project_structure = """
my_project/
├── config/
│   └── simulation_config.yaml
├── structures/
│   ├── protein.pdb
│   └── ligand.sdf
└── output/
"""
