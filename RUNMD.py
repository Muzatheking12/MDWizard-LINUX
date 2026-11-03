#!/usr/bin/env python3

"""
Execute run.sh for every DATAX_ folder in the current directory, one after another or all at once,
depending on the PARALLEL setting in each folder's md_settings.txt. The number of replicates is 
read from the same file. 
The run.sh script is responsible for starting the MD python scripts in the FD virtual environment, 
and for starting the replicates in their own folders.

Usage:
    cd <MDWizard-LINUX folder>
    python3 RUNMD.py

"""

import os
import shutil
import signal
import subprocess
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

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


# ---- clean stop (Ctrl+C, kill, closing the terminal) --------------------------------------------------------------
# Every run.sh is started in its OWN process group (start_new_session=True), so one os.killpg() reaches run.sh AND
# everything it launched (the MD python processes, background replicates, ...). Killing run.sh alone would leave
# those running. The stop is escalated, each step going to the whole group:
#   SIGINT  -> python MD scripts unwind like on a normal Ctrl+C (close files, ...)
#   SIGTERM -> for whatever ignored SIGINT (bash makes background `&` jobs ignore it)
#   SIGKILL -> last resort
GRACE_SIGINT = 10                   # seconds to wait after SIGINT before escalating
GRACE_SIGTERM = 5                   # seconds to wait after SIGTERM before escalating
GRACE_SIGKILL = 2
POLL_SECONDS = 0.25                 # how often a running folder checks whether a stop was requested
 
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def _on_stop_signal(signum, frame):
    """Ctrl+C / SIGTERM / SIGHUP: just raise the shared flag. The folders being run notice it and stop their own
    process group, so nothing is torn down half-way and no worker prints a traceback."""
    already = bool(_STOP.value)
    _STOP.value = 1
    if _MAIN_PID is None:           # main process only; os.write is safe inside a signal handler
        if already:
            msg = "\nAlready stopping - please wait...\n"
        else:
            msg = (f"\n{signal.Signals(signum).name} received: stopping all MD runs "
                   f"(SIGINT, then SIGTERM after {GRACE_SIGINT} s, then SIGKILL after {GRACE_SIGTERM} s more)...\n")
        os.write(2, msg.encode())


def _init_worker(stop_flag, main_pid):
    """Runs once in every pool worker."""
    global _STOP, _MAIN_PID
    _STOP = stop_flag
    _MAIN_PID = main_pid
    # The terminal sends Ctrl+C to the workers too: have them raise the same flag instead of dying with a traceback.
    # (A handler, not SIG_IGN: an ignored signal would be inherited by run.sh and the MD processes.)
    for sig in STOP_SIGNALS:
        signal.signal(sig, _on_stop_signal)


def _stop_requested() -> bool:
    return _STOP is not None and bool(_STOP.value)


def _main_died() -> bool:
    """True in a pool worker whose main process is gone (e.g. kill -9): nobody is left to tell it to stop."""
    return _MAIN_PID is not None and os.getppid() != _MAIN_PID


def _exit_if_orphaned() -> None:
    """A pool worker whose main process is gone ends itself, so no idle worker is left behind."""
    if _main_died():
        os._exit(1)


def _sleep_unless_stopped(seconds: float) -> bool:
    """Sleep up to `seconds`; return True as soon as a stop is requested."""
    end = time.monotonic() + seconds
    while not (_stop_requested() or _main_died()):
        remaining = end - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(POLL_SECONDS, remaining))
    return True


def _group_alive(proc: subprocess.Popen, pgid: int) -> bool:
    proc.poll()                     # reap run.sh if it already ended - a zombie would keep the group "alive"
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _stop_process_group(proc: subprocess.Popen, label: str) -> None:
    """Stop run.sh and everything it started: SIGINT, then SIGTERM, then SIGKILL, each sent to the whole group."""
    pgid = proc.pid                 # start_new_session=True made run.sh the leader of its own group
    for sig, grace in ((signal.SIGINT, GRACE_SIGINT), (signal.SIGTERM, GRACE_SIGTERM), (signal.SIGKILL, GRACE_SIGKILL)):
        if not _group_alive(proc, pgid):
            return
        print(f"{label}: stop requested - sending {sig.name} to its processes (waiting up to {grace} s)...", flush=True)
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if not _group_alive(proc, pgid):
                return
            time.sleep(0.1)
    print(f"WARNING: {label}: some processes are still alive after SIGKILL (process group {pgid}).", flush=True)
 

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


def run_folder(folder: str, replicates: int, parallel: bool, start_delay: float = 0.0) -> Optional[int]:
    """Run run.sh for one DATAX_ folder and return its exit code.

    Returns None when a stop was requested: the folder was never started, or its whole process group was stopped.
    
    Module-level so it can be pickled and sent to a 'spawn' worker. Only plain, picklable
    values go in and out (str / int / bool / float), and nothing here touches CUDA itself:
    every CUDA context is created inside the run.sh child, i.e. fresh per folder.
    """
    if start_delay > 0 and _sleep_unless_stopped(start_delay):      # stagger the starts a little
        _exit_if_orphaned()
        return None
    if _stop_requested():
        return None

    env = dict(os.environ)
    # PARALLEL = true : the folder's replicates run at the same time, and the folder is started together with
    #                   the other PARALLEL folders.
    # PARALLEL = false: one folder after another, its replicates one after another.
    env['PARALLEL_REPLICATES'] = '1' if parallel else '0'
    args = ['bash', str(BASH_SCRIPT), str(replicates), folder]

    try:
        # result = subprocess.run(args, cwd=MAIN_DIR, env=env)     # waits until this folder is finished
            # Own process group (see "clean stop" above). The terminal's Ctrl+C therefore no longer hits run.sh directly:
        # it is passed on, on purpose, by _stop_process_group().
        proc = subprocess.Popen(args, cwd=MAIN_DIR, env=env, start_new_session=True)
    except OSError as exc:
        print(f"WARNING: {folder}: could not start run.sh ({exc}).", flush=True)
        return -1

    while proc.poll() is None:                                      # waits until this folder is finished
        if _stop_requested() or _main_died():
            _stop_process_group(proc, folder)
            _exit_if_orphaned()
            return None
        time.sleep(POLL_SECONDS)
    # return result.returncode    
    return proc.returncode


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
    global _STOP
    _STOP = mp.RawValue('b', 0)     # shared stop flag, see "clean stop" above
    for sig in STOP_SIGNALS:
        signal.signal(sig, _on_stop_signal)

    failed = []
    stopped = []                    # folders interrupted, or never started, because of a stop request
    jobs = collect_jobs(failed)

    serial = [f for f in jobs if not jobs[f]["parallel"]]
    parallel = [f for f in jobs if jobs[f]["parallel"]]

    # 1) PARALLEL = false folders: one after another
    for n, folder in enumerate(serial, start=1):
        if _stop_requested():
            stopped.extend(serial[n - 1:])
            break
        print(f"===== [{n}/{len(serial)}] {folder}: starting ({jobs[folder]['replicates']} replicate(s)) =====", flush=True)
        code = run_folder(folder, jobs[folder]["replicates"], False)
        if code is None:
            stopped.append(folder)
        elif code != 0:
            print(f"WARNING: {folder} finished with errors (exit code {code}).", flush=True)
            failed.append(folder)
        else:
            print(f"===== [{n}/{len(serial)}] {folder}: done =====", flush=True)

    # 2) PARALLEL = true folders: all at once, one worker process per folder
    if parallel and _stop_requested():
        stopped.extend(parallel)
    elif parallel:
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
                if code is None:
                    print(f"{folder} stopped", flush=True)
                    stopped.append(folder)
                    continue
                print(f"{folder} finished (exit code {code})", flush=True)
         
                if code != 0:
                    failed.append(folder)

    if failed:
        print("Folders with errors:", ", ".join(failed))
    if stopped:
        print("Stopped before finishing:", ", ".join(stopped))
        sys.exit(130)                       # 128 + SIGINT, the usual "interrupted" exit code
 

if __name__ == "__main__":
    # Force 'spawn' start method so each worker gets a fresh, clean CUDA context
    mp.set_start_method("spawn", force=True)
    main()
