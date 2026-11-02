import os
import shutil
import subprocess
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


MAIN_DIR = Path(__file__).resolve().parent
BASH_SCRIPT = MAIN_DIR / 'run.sh'

# Every DATAX_<name> folder holds its OWN md_settings.txt (the CONFIG export writes it there) and analysis.py reads
# <folder>/md_settings.txt, so REPLICATES and PARALLEL are read from the folder's file too.
SETTINGS_NAME = 'md_settings.txt'
# Old layout: one md_settings.txt next to the DATAX_ folders. A folder without a file of its own gets a copy of it,
# so that analysis.py (which reads the folder's file) finds its settings.
SHARED_SETTINGS = MAIN_DIR / SETTINGS_NAME

# Seconds between the starts of the PARALLEL folders (keeps them from all hitting the GPU in the same instant).
START_STAGGER = 5


def load_settings(path: Path) -> dict:
    settings = {}
    with path.open('r') as f:
        for line in f:
            line = line.strip()
            if not line or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip().strip("'").strip('"')
            settings[key] = value
    return settings


def run_folder(folder: str, replicates: int, parallel: bool, start_delay: float = 0.0) -> int:
    """Run run.sh for one DATAX_ folder and return its exit code.

    Module-level so it can be pickled and sent to a 'spawn' worker. Only plain, picklable
    values go in and out (str / int / bool / float), and nothing here touches CUDA itself:
    every CUDA context is created inside the run.sh child, i.e. fresh per folder.
    """
    if start_delay > 0:
        time.sleep(start_delay)                  # stagger the starts a little

    env = dict(os.environ)
    # PARALLEL = true : the folder's replicates run at the same time, and the folder is started together with
    #                   the other PARALLEL folders.
    # PARALLEL = false: one folder after another, its replicates one after another.
    env['PARALLEL_REPLICATES'] = '1' if parallel else '0'
    args = ['bash', str(BASH_SCRIPT), str(replicates), folder]

    try:
        result = subprocess.run(args, cwd=MAIN_DIR, env=env)     # waits until this folder is finished
    except OSError as exc:
        print(f"WARNING: {folder}: could not start run.sh ({exc}).", flush=True)
        return -1
    return result.returncode


def collect_jobs(failed: list) -> dict:
    """Find the DATAX_ folders and read their settings. Folders that cannot be used are appended to `failed`."""
    pdb_folders = sorted(
        p for p in MAIN_DIR.iterdir()
        if p.name.split('_')[0] == 'DATAX' and p.is_dir()
    )

    jobs = {}                               # folder name -> {"replicates": int, "parallel": bool}
    for folder in pdb_folders:
        name = folder.name
        own = folder / SETTINGS_NAME
        if not own.is_file():
            if SHARED_SETTINGS.is_file():
                shutil.copyfile(SHARED_SETTINGS, own)
                print(f"NOTE: {name} had no {SETTINGS_NAME}: copied the one beside the folders into it.", flush=True)
            else:
                print(f"WARNING: {name}: no {SETTINGS_NAME} in the folder - skipped.", flush=True)
                failed.append(name)
                continue
        try:
            settings = load_settings(own)
            jobs[name] = {
                "replicates": int(settings['REPLICATES']),
                "parallel": settings.get('PARALLEL', 'false').strip().lower() == 'true',
            }
        except (OSError, KeyError, ValueError) as exc:
            print(f"WARNING: {name}: cannot read REPLICATES from {own} ({exc}) - skipped.", flush=True)
            failed.append(name)
    return jobs


def main():
    failed = []
    jobs = collect_jobs(failed)

    serial = [f for f in jobs if not jobs[f]["parallel"]]
    parallel = [f for f in jobs if jobs[f]["parallel"]]

    # 1) PARALLEL = false folders: one after another
    for n, folder in enumerate(serial, start=1):
        print(f"===== [{n}/{len(serial)}] {folder}: starting ({jobs[folder]['replicates']} replicate(s)) =====", flush=True)
        code = run_folder(folder, jobs[folder]["replicates"], False)
        if code != 0:
            print(f"WARNING: {folder} finished with errors (exit code {code}).", flush=True)
            failed.append(folder)
        else:
            print(f"===== [{n}/{len(serial)}] {folder}: done =====", flush=True)

    # 2) PARALLEL = true folders: all at once, one worker process per folder
    if parallel:
        summary = ", ".join("%s: %d replicate(s)" % (f, jobs[f]["replicates"]) for f in parallel)
        print(f"PARALLEL mode: starting {len(parallel)} folder(s) at once ({summary})", flush=True)

        # Passing the spawn context explicitly as well keeps the pool on 'spawn' even if the
        # global start method is ever changed elsewhere.
        with ProcessPoolExecutor(max_workers=len(parallel), mp_context=mp.get_context("spawn")) as pool:
            futures = {
                pool.submit(run_folder, folder, jobs[folder]["replicates"], True, i * START_STAGGER): folder
                for i, folder in enumerate(parallel)
            }
            for future in as_completed(futures):
                folder = futures[future]
                try:
                    code = future.result()
                except Exception as exc:        # worker crashed / pool broke
                    print(f"WARNING: {folder}: worker failed ({exc!r}).", flush=True)
                    failed.append(folder)
                    continue
                print(f"{folder} finished (exit code {code})", flush=True)
                if code != 0:
                    failed.append(folder)

    if failed:
        print("Folders with errors:", ", ".join(failed))


if __name__ == "__main__":
    # Force 'spawn' start method so each worker gets a fresh, clean CUDA context
    mp.set_start_method("spawn", force=True)
    main()
