import os
import subprocess
import time


mainfile = os.path.dirname(os.path.abspath(__file__))
bashx = os.path.join(mainfile, r'run.sh')
settingstxt = os.path.join(mainfile, r'md_settings.txt')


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


settings = load_settings(settingstxt)
REPLICATES =  int(settings['REPLICATES'])
# PARALLEL = true in md_settings.txt: ALL folders and ALL replicates run at the same time.
# PARALLEL = false (default): one folder after another, its replicates one after another.
PARALLEL = settings.get('PARALLEL', 'false').strip().lower() == 'true'

pdb_folders = sorted(
    i for i in os.listdir(mainfile)
    if i.split('_')[0] == 'DATAX' and os.path.isdir(os.path.join(mainfile, i))
)

env = dict(os.environ)
env['PARALLEL_REPLICATES'] = '1' if PARALLEL else '0'

failed = []
if PARALLEL:
    print(f"PARALLEL mode: starting {len(pdb_folders)} folder(s) x {REPLICATES} replicate(s) at once", flush=True)
    procs = []
    for PDBFOLDER in pdb_folders:
        args = ['bash', bashx, str(REPLICATES), PDBFOLDER]
        procs.append((PDBFOLDER, subprocess.Popen(args, cwd=mainfile, env=env)))
        time.sleep(5)                       # stagger the starts a little
    for PDBFOLDER, p in procs:
        p.wait()
        print(f"{PDBFOLDER} finished (exit code {p.returncode})", flush=True)
        if p.returncode != 0:
            failed.append(PDBFOLDER)
else:
    for n, PDBFOLDER in enumerate(pdb_folders, start=1):
        print(f"===== [{n}/{len(pdb_folders)}] {PDBFOLDER}: starting =====", flush=True)
        args = ['bash', bashx, str(REPLICATES), PDBFOLDER]
        result = subprocess.run(args, cwd=mainfile, env=env)     # waits until this folder is finished
        if result.returncode != 0:
            print(f"WARNING: {PDBFOLDER} finished with errors (exit code {result.returncode}).", flush=True)
            failed.append(PDBFOLDER)
        else:
            print(f"===== [{n}/{len(pdb_folders)}] {PDBFOLDER}: done =====", flush=True)

if failed:
    print("Folders with errors:", ", ".join(failed))
