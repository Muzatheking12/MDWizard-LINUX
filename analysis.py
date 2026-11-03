# import os as _os
# import sys as _sys


# _here = _os.path.dirname(_os.path.abspath(__file__))
# _sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here] + [_here]

import os
import sys
import time
import codecs
import atexit
import threading


mainpathx = os.path.dirname(os.path.abspath(__file__)) 
REPLICATE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
PDBID = sys.argv[2] if len(sys.argv) > 2 else 'EROR'
pdb_folder = os.path.join(mainpathx, PDBID)          
settings_txt = os.path.join(pdb_folder, 'md_settings.txt')


import shutil

mainpath = os.path.join(pdb_folder, f"replicate_{REPLICATE}")
cofactor_path = os.path.join(mainpath, 'cofactor')
inputfiles = os.path.join(mainpath, 'inputfiles')

if os.path.exists(mainpath):
    # Re-running replicate N: keep the earlier results instead of overwriting.
    _old = f"{mainpath}_old_{time.strftime('%Y%m%d_%H%M%S')}"
    _n = 1
    while os.path.exists(_old):
        _old = f"{mainpath}_old_{time.strftime('%Y%m%d_%H%M%S')}_{_n}"
        _n += 1
    os.rename(mainpath, _old)
    print(f"Moved existing {mainpath} -> {_old}")

os.makedirs(mainpath)
# Copy the inputs, but not output/replicate folders left behind by earlier runs.
_skip = shutil.ignore_patterns("output", "output_*", "replicate_*")
for _name in ("inputfiles", "cofactor"):
    _src = os.path.join(pdb_folder, _name)
    if os.path.isdir(_src):
        shutil.copytree(_src, os.path.join(mainpath, _name), ignore=_skip)


def start_full_log(log_path):
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    log_file = open(log_path, "a", encoding="utf-8", errors="replace")
    log_file.write("\n" + "=" * 80 + "\n")
    log_file.write("RUN STARTED " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    log_file.write("=" * 80 + "\n")
    log_file.flush()

    sys.stdout.flush()
    sys.stderr.flush()
    orig_out = os.dup(1)                 # real terminal
    read_fd, write_fd = os.pipe()
    os.dup2(write_fd, 1)                 # stdout -> pipe
    os.dup2(write_fd, 2)                 # stderr -> pipe
    os.close(write_fd)
    # fd 1/2 now point at a pipe, so give Python NEW (non-seekable) stdout/stderr
    # objects. Keeping the old ones breaks sys.stdout.reconfigure(...) in
    # MDwizard.utils.info_logger with "Illegal seek" when stdout was a file.
    sys.stdout = os.fdopen(1, "w", buffering=1, encoding="utf-8", errors="replace", closefd=False)
    sys.stderr = os.fdopen(2, "w", buffering=1, encoding="utf-8", errors="replace", closefd=False)

    def pump():
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with os.fdopen(read_fd, "rb", buffering=0) as reader:
            while True:
                chunk = reader.read(4096)
                if not chunk:
                    break
                try:
                    os.write(orig_out, chunk)      # keep showing in terminal
                except OSError:
                    pass
                log_file.write(decoder.decode(chunk))
                log_file.flush()
        log_file.write("\nRUN ENDED " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        log_file.close()

    thread = threading.Thread(target=pump, daemon=True)
    thread.start()

    def finish():
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os.dup2(orig_out, 1)             # closes the pipe's write ends -> EOF
        os.dup2(orig_out, 2)
        thread.join(timeout=10)

    atexit.register(finish)


start_full_log(os.path.join(mainpath, "md_full.log"))

from MDwizard.main.quickrun import quickrun
import shutil


# if len(sys.argv) < 2:
#     raise SystemExit("Usage: python run.py <mainpath>")


def load_settings(path):
    """
    Parse a 'key = value' settings file (one setting per line) into a dict.
    Strips surrounding whitespace and single/double quotes from values,
    so both platform = 'CUDA' and platform = CUDA parse the same way.
    """
    settings = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip().strip("'").strip('"')
            settings[key] = value
    return settings


# Get SETTINGS from APP
settings = load_settings(settings_txt)
TOTALFRAMES = int(settings['TOTALFRAMES'])
INPUT_NS = float(settings['INPUT_NS'])
INPUT_Timestep = int(settings['INPUT_Timestep'])
TEMPERATURE = int(settings['TEMPERATURE'])
# MMPBSA_STARTFRAME_REQUESTED = int(settings['MMPBSA_STARTFRAME_REQUESTED'])
# MMPBSA_ENDFRAME_REQUESTED = int(settings['MMPBSA_ENDFRAME_REQUESTED'])
# MMPBSA_INTERVAL_REQUESTED = int(settings['MMPBSA_INTERVAL_REQUESTED'])
# MMPBSA_task = settings['MMPBSA_task'].strip().lower() == 'true'
cofactor_charge = settings['cofactor_charge']
solvent_model = settings['solvent_model']
box_buffer = float(settings['box_buffer'])
ionic_strength = float(settings['ionic_strength'])
Pressure = float(settings['Pressure'])
platform = settings['platform']
positive_ion = settings['positive_ion']
negative_ion = settings['negative_ion']
heating_step = int(settings['heating_step'])
heating_interval = int(settings['heating_interval'])
minimization_step = int(settings['minimization_step'])
solvent_ph = float(settings['solvent_pH'])
pbc = settings['PBC']
ff_protein = settings.get('ff_protein', 'amber14-all.xml')   # 'amber14-all.xml' | 'amber19-all.xml'
ff_water = settings.get('ff_water', 'amber14/tip3pfb.xml')   # amber14|amber19 / tip3pfb|tip4pfb .xml

# Separate NPT equilibration stage (set in the app's MD Settings). .get() with
# defaults so an older settings.txt without these keys still works.
NPT_EQUILIBRATION = settings.get('NPT_EQUILIBRATION', 'true').strip().lower() == 'true'
NPT_STEPS = int(float(settings.get('NPT_STEPS', '50000')))

# Position restraints during heating + NPT equilibration (set in the app's MD Settings). Old settings
# files without these keys run unrestrained, as before.
RESTRAINT = settings.get('RESTRAINT', 'false').strip().lower() == 'true'
RESTRAINT_K = float(settings.get('RESTRAINT_K', '1000'))
NPT_FREE_STEPS = int(float(settings.get('NPT_FREE_STEPS', '0')))

triclinic_alpha = float(settings.get('triclinic_alpha', 90.0))
triclinic_beta = float(settings.get('triclinic_beta', 90.0))
triclinic_gamma = float(settings.get('triclinic_gamma', 90.0))




for item in os.listdir(mainpath):
    item_path = os.path.join(mainpath, item)

    # if os.path.isdir(item_path) and item in ["output", "config"]:
    #     shutil.rmtree(item_path)
    #     print(f"Deleted: {item_path}")


pathx = ""
cofactor_dict = {}
if os.path.exists(cofactor_path):
    for i in os.listdir(cofactor_path):
        if i.endswith(".sdf"):
            pathx = os.path.join(cofactor_path, i)
            base, ext = os.path.splitext(i)
            print(base, "cofactor found")
            if os.path.exists(pathx):
                cofactor_dict = {base: pathx}


def ns_to_steps(ns, timestep_ps):
    """
    Convert MD simulation time (ns) to OpenMM integration steps.

    Parameters:
        ns: simulation time in nanoseconds (can be int or float)
        timestep_ps: integrator timestep in picoseconds

    Returns:
        number of MD steps (at least 1)

    Uses round() rather than int() (truncation). ns*1000/timestep_ps often
    "should" be an exact integer (e.g. 80.9874 ns / 0.004 ps = 20246850
    steps exactly), but floating-point representation error commonly lands
    the actual computed value just BELOW that integer (e.g.
    20246849.999999996) since most timesteps like 0.002/0.004 aren't
    exactly representable in binary floating point. int() truncates toward
    zero, silently dropping that last step every time this happens (~27%
    of random ns/timestep combinations, verified) -- a one-directional
    bug that always simulates slightly LESS time than requested, never
    more. round() correctly recovers the intended integer in these cases.
    """
    return max(1, round((ns * 1000) / timestep_ps))


def calculate_snapshot_interval(total_steps, target_frames=5000):
    """
    Compute the trajectory reporting interval (in MD steps) so that
    approximately `target_frames` frames get written -- and report how many
    frames will ACTUALLY be produced, since that can come out lower than
    target_frames whenever the simulation is short relative to the target
    (e.g. total_steps=1000 with target_frames=5000 can only ever produce
    1000 frames at best, at interval=1 -- you cannot report MORE frames
    than there are steps).

    *** FIXED ***: the previous version took `ns` as a parameter but never
    used it, silently reading a module-level `total_steps` global instead
    (only "worked" because that global happened to already hold the right
    value by the time this was called -- fragile and confusing). This
    version takes total_steps directly and has no hidden global dependency.

    Parameters:
        total_steps (int): Total number of MD integration steps.
        target_frames (int): Desired number of trajectory frames.

    Returns:
        tuple:
            snapshot_interval (int): MD steps between each saved frame.
                Always >= 1.
            actual_frames (int): The real number of frames this interval
                will produce. May be LESS than target_frames if the
                simulation is too short -- always check this, don't assume
                target_frames was actually achieved.
    """
    snapshot_interval = max(1, total_steps // target_frames)
    actual_frames = max(1, total_steps // snapshot_interval)
    return snapshot_interval, actual_frames


def compute_mmpbsa_frame_range(actual_frames, requested_start, requested_end, requested_interval):
    """
    Clamp the MM/PBSA startframe/endframe/interval against the REAL number
    of frames the trajectory will actually contain (`actual_frames`),
    instead of trusting hardcoded values that may exceed it.

    Why this matters: cpptraj/MMPBSA.py raises a hard error
    ("start frame (%d) > total frames (%d)") if startframe or endframe
    exceeds the trajectory's real frame count -- which WILL happen for any
    short/test-scale run (like the 0.002 ns example below) if you leave
    endframe hardcoded at a value like 500 while the run only actually
    produces a handful of frames.

    Guarantees on the returned values:
      - 1 <= startframe <= endframe <= actual_frames
      - interval >= 1 always (never 0, which cpptraj/MMPBSA.py would reject)

    Returns:
        tuple: (startframe, endframe, interval), all guaranteed valid.
    """
    startframe = max(1, min(requested_start, actual_frames))
    endframe = max(startframe, min(requested_end, actual_frames))
    interval = max(1, requested_interval)

    if requested_end > actual_frames:
        print(
            f"WARNING: requested mmpbsa_endframe={requested_end} exceeds the "
            f"{actual_frames} frame(s) this run will actually produce. "
            f"Clamped to endframe={endframe}."
        )
    if requested_interval < 1:
        print(
            f"WARNING: requested mmpbsa_interval={requested_interval} is invalid "
            f"(must be >= 1). Clamped to interval={interval}."
        )

    return startframe, endframe, interval



def convert_fs_to_ps(FS):

      PS = FS / 1000
      return PS

timestep = convert_fs_to_ps(INPUT_Timestep)


total_steps = ns_to_steps(INPUT_NS, timestep)
interval_snapshots, actual_frames = calculate_snapshot_interval(total_steps, TOTALFRAMES)


print("MD SIMULATION TIMESCALE", INPUT_NS, "ns")
print("MD SIMULATION TIMESCALE", timestep, "ps")
print("MD SIMULATION TOTAL STEPS", total_steps)
print("MD SIMULATION TRAJECTORY INTERVAL", interval_snapshots)
print("MD SIMULATION ACTUAL FRAMES TO BE WRITTEN", actual_frames)
if NPT_EQUILIBRATION:
    print("NPT EQUILIBRATION", NPT_STEPS, "steps =", NPT_STEPS * timestep, "ps")
else:
    print("NPT EQUILIBRATION OFF")

if RESTRAINT:
    print("POSITION RESTRAINTS", RESTRAINT_K, "kJ/mol/nm^2 on heating +",
          "restrained NPT" if NPT_EQUILIBRATION else "(NPT off)",
          "; unrestrained NPT:", NPT_FREE_STEPS, "steps")
else:
    print("POSITION RESTRAINTS OFF")

if actual_frames < TOTALFRAMES:
    print(
        f"WARNING: target was {TOTALFRAMES} frames, but this run (total_steps="
        f"{total_steps}) can only produce {actual_frames} frame(s) even at the "
        f"minimum interval of 1 step. Increase INPUT_NS or decrease "
        f"INPUT_Timestep if you need more frames."
    )


# mmpbsa_startframe, mmpbsa_endframe, mmpbsa_interval = compute_mmpbsa_frame_range(
#     actual_frames,
#     MMPBSA_STARTFRAME_REQUESTED,
#     MMPBSA_ENDFRAME_REQUESTED,
#     MMPBSA_INTERVAL_REQUESTED,
# )
# print(
#     f"MMPBSA FRAME RANGE: startframe={mmpbsa_startframe}, "
#     f"endframe={mmpbsa_endframe}, interval={mmpbsa_interval}"
# )



statexml = os.path.join(mainpath, 'state.xml')
protein = None
ligand = None
for i in os.listdir(inputfiles):
    if i.endswith(".pdb"):
        protein = os.path.join(inputfiles, i)
        print(protein)
    if i.endswith(".sdf"):
        ligand = os.path.join(inputfiles, i)
        print(ligand)

if protein is None:
    raise FileNotFoundError(f"No .pdb file found in {inputfiles}")
if ligand is None:
    raise FileNotFoundError(f"No .sdf file found in {inputfiles}")


quickrun(
    protein_file=protein,
    ligand_file=ligand,
    nsteps=total_steps,
    npt_equilibration=NPT_EQUILIBRATION,
    npt_steps=NPT_STEPS,
    restraint_k=RESTRAINT_K if RESTRAINT else 0.0,
    npt_free_steps=NPT_FREE_STEPS if RESTRAINT else 0,
    platform_name=platform,
    md_npt=True,
    md_pressure=Pressure,
    integrator_temperature=TEMPERATURE,
    integrator_timestep=timestep,
    solv_pH=solvent_ph,
    mmpbsa=False,
    # mmpbsa_startframe=mmpbsa_startframe,
    # mmpbsa_endframe=mmpbsa_endframe,
    # mmpbsa_interval=mmpbsa_interval,
    path_base=mainpath,
    solv_negative_ion=negative_ion,  # Negative ion type (Cl-, Br-, F-, I-)
    solv_positive_ion=positive_ion,
    ff_protein=ff_protein,  # Protein force field (amber14-all.xml, amber19-all.xml)
    ff_water=ff_water,  # Water force field (amber14/tip3pfb.xml, amber19/tip3pfb.xml, amber14/tip4pfb.xml, amber19/tip4pfb.xml)
    solv_model= solvent_model, # Water model (tip3p, spce, tip4pew, tip5p)
    solv_box_buffer=box_buffer,  # Solvent box padding (nanometer)
    solv_ionic_strength=ionic_strength,  # Ionic strength (M)
    solv_box_shape=pbc,  # 'cubic' | 'orthorhombic' | 'truncated_octahedron' | 'rhombic_dodecahedron' | 'triclinic'
    solv_triclinic_alpha=triclinic_alpha,  # degrees; only used if solv_box_shape == 'triclinic'
    solv_triclinic_beta=triclinic_beta,    # degrees; only used if solv_box_shape == 'triclinic'
    solv_triclinic_gamma=triclinic_gamma,  # degrees; only used if solv_box_shape == 'triclinic'
    md_save_interval=interval_snapshots,
    emin_heating_interval=heating_interval,  # Steps per heating interval
    emin_heating_step=heating_step,  # Heating step size
    emin_steps=minimization_step,  # Number of minimization steps
    emin_target_temp=TEMPERATURE,
    cofactor_sdfs=cofactor_dict,
    cofactor_charge_method=cofactor_charge,  
    rmsd_ligand_selection='resname LIG'
)
