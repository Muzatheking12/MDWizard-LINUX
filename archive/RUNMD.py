import os
import shutil
import subprocess
import time


mainfile = os.path.dirname(os.path.abspath(__file__))
bashx = os.path.join(mainfile, r'run.sh')

# Every DATAX_<name> folder holds its OWN md_settings.txt (the CONFIG export writes it there) and analysis.py reads
# <folder>/md_settings.txt, so REPLICATES and PARALLEL are read from the folder's file too.
SETTINGS_NAME = 'md_settings.txt'
# Old layout: one md_settings.txt next to the DATAX_ folders. A folder without a file of its own gets a copy of it,
# so that analysis.py (which reads the folder's file) finds its settings.
shared_settingstxt = os.path.join(mainfile, SETTINGS_NAME)


def load_settings(path):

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


pdb_folders = sorted(
    i for i in os.listdir(mainfile)
    if i.split('_')[0] == 'DATAX' and os.path.isdir(os.path.join(mainfile, i))
)

failed = []
jobs = {}                               # folder -> {"replicates": int, "parallel": bool}
for PDBFOLDER in pdb_folders:
    own = os.path.join(mainfile, PDBFOLDER, SETTINGS_NAME)
    if not os.path.isfile(own):
        if os.path.isfile(shared_settingstxt):
            shutil.copyfile(shared_settingstxt, own)
            print(f"NOTE: {PDBFOLDER} had no {SETTINGS_NAME}: copied the one beside the folders into it.", flush=True)
        else:
            print(f"WARNING: {PDBFOLDER}: no {SETTINGS_NAME} in the folder - skipped.", flush=True)
            failed.append(PDBFOLDER)
            continue
    try:
        settings = load_settings(own)
        jobs[PDBFOLDER] = {
            "replicates": int(settings['REPLICATES']),
            # PARALLEL = true : the folder's replicates run at the same time, and the folder is started together with
            #                   the other PARALLEL folders.
            # PARALLEL = false: one folder after another, its replicates one after another.
            "parallel": settings.get('PARALLEL', 'false').strip().lower() == 'true',
        }
    except (OSError, KeyError, ValueError) as exc:
        print(f"WARNING: {PDBFOLDER}: cannot read REPLICATES from {own} ({exc}) - skipped.", flush=True)
        failed.append(PDBFOLDER)


def command_and_env(folder):
    env = dict(os.environ)
    env['PARALLEL_REPLICATES'] = '1' if jobs[folder]["parallel"] else '0'
    return ['bash', bashx, str(jobs[folder]["replicates"]), folder], env


serial = [f for f in jobs if not jobs[f]["parallel"]]
parallel = [f for f in jobs if jobs[f]["parallel"]]

# 1) PARALLEL = false folders: one after another
for n, PDBFOLDER in enumerate(serial, start=1):
    print(f"===== [{n}/{len(serial)}] {PDBFOLDER}: starting ({jobs[PDBFOLDER]['replicates']} replicate(s)) =====", flush=True)
    args, env = command_and_env(PDBFOLDER)
    result = subprocess.run(args, cwd=mainfile, env=env)     # waits until this folder is finished
    if result.returncode != 0:
        print(f"WARNING: {PDBFOLDER} finished with errors (exit code {result.returncode}).", flush=True)
        failed.append(PDBFOLDER)
    else:
        print(f"===== [{n}/{len(serial)}] {PDBFOLDER}: done =====", flush=True)

# 2) PARALLEL = true folders: all at once
if parallel:
    summary = ", ".join("%s: %d replicate(s)" % (f, jobs[f]["replicates"]) for f in parallel)
    print(f"PARALLEL mode: starting {len(parallel)} folder(s) at once ({summary})", flush=True)
    procs = []
    for PDBFOLDER in parallel:
        args, env = command_and_env(PDBFOLDER)
        procs.append((PDBFOLDER, subprocess.Popen(args, cwd=mainfile, env=env)))
        time.sleep(5)                       # stagger the starts a little
    for PDBFOLDER, p in procs:
        p.wait()
        print(f"{PDBFOLDER} finished (exit code {p.returncode})", flush=True)
        if p.returncode != 0:
            failed.append(PDBFOLDER)

if failed:
    print("Folders with errors:", ", ".join(failed))
