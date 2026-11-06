#!/usr/bin/env python3

"""
Execute run.sh for every DATAX_ folder in the current directory, one after another or all at once,
depending on the PARALLEL setting in each folder's md_settings.txt. The number of replicates is 
read from the same file. 
The run.sh script is responsible for starting the MD python scripts in the FD virtual environment, 
and for starting the replicates in their own folders.

    PARALLEL = false  (default)  the folder runs on its own; these folders run first, one after another
    PARALLEL = true              the folder is started together with the other PARALLEL folders

Ctrl+C (or SIGTERM / SIGHUP) stops every running folder: SIGINT, then SIGTERM, then SIGKILL, each sent to the
folder's whole process group. Pressing Ctrl+C again skips to the next step.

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
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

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
POLL_SECONDS = 0.25                 # how often running folders are checked

# ---- clean stop (Ctrl+C, kill, closing the terminal) --------------------------------------------------------------
# Every run.sh is started in its OWN process group (start_new_session=True), so one os.killpg() reaches run.sh AND
# everything it launched (the MD python processes, background replicates, ...). Killing run.sh alone would leave
# those running. The stop is escalated, each step going to the whole group:
#   SIGINT  -> python MD scripts unwind like on a normal Ctrl+C (close files, ...)
#   SIGTERM -> for whatever ignored SIGINT (bash makes background `&` jobs ignore it)
#   SIGKILL -> last resort
STOP_STEPS = ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 2))
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def log(message: str) -> None:
    try:
        print(message, flush=True)
    except OSError:                 # terminal already closed (SIGHUP): the stop below must still complete
        pass


class StopRequest:
    """Counts the stop signals received. Everything runs in the main process, so this is a plain object: the signal
    handler only counts, and the loops below notice it and do the actual stopping. Every signal after the first one
    asks to skip to the next, harsher step of the stop."""

    def __init__(self) -> None:
        self.count = 0

    def __bool__(self) -> bool:
        return self.count > 0

    def install(self) -> None:
        for sig in STOP_SIGNALS:
            # `nohup python3 RUNMD.py &` ignores SIGHUP on purpose: leave it that way.
            if sig == signal.SIGHUP and signal.getsignal(sig) == signal.SIG_IGN:
                continue
            signal.signal(sig, self._on_signal)

    def _on_signal(self, signum, frame) -> None:
        self.count += 1
        if self.count == 1:
            msg = (f"\n{signal.Signals(signum).name} received: stopping all MD runs "
                   f"(SIGINT, then SIGTERM after {STOP_STEPS[0][1]} s, then SIGKILL after {STOP_STEPS[1][1]} s more). "
                   f"Press Ctrl+C again to skip to the next step.\n")
        else:
            msg = "\nSkipping to the next step...\n"
        try:
            os.write(2, msg.encode())       # os.write, not print: safe inside a signal handler
        except OSError:
            pass


@dataclass
class Job:
    """One DATAX_ folder."""
    name: str
    replicates: int
    parallel: bool
    label: str = ''
    proc: Optional[subprocess.Popen] = None
    exit_code: Optional[int] = None
    stopped: bool = False               # interrupted, or never started, because of a stop request

    def group_alive(self) -> bool:
        """True while run.sh or anything it started is still running (start_new_session made run.sh the group leader)."""
        if self.proc is None:
            return False
        self.proc.poll()                # reap run.sh if it already ended - a zombie would keep the group "alive"
        try:
            os.killpg(self.proc.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def signal_group(self, sig: signal.Signals) -> None:
        if self.proc is None:
            return None
        try:
            os.killpg(self.proc.pid, sig)
        except ProcessLookupError:
            pass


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


def collect_jobs(skipped: List[str]) -> List[Job]:
    """Find the DATAX_ folders and read their settings. Folders that cannot be used are appended to `skipped`."""
    folders = sorted(
        p for p in MAIN_DIR.iterdir()
        if p.name.split('_')[0] == 'DATAX' and p.is_dir()
    )

    jobs = []
    for folder in folders:
        name = folder.name
        own = folder / SETTINGS_NAME
        if not own.is_file():
            if SHARED_SETTINGS.is_file():
                shutil.copyfile(SHARED_SETTINGS, own)
                log(f"NOTE: {name} had no {SETTINGS_NAME}: copied the one beside the folders into it.")
            else:
                log(f"WARNING: {name}: no {SETTINGS_NAME} in the folder - skipped.")
                skipped.append(name)
                continue
        try:
            settings = load_settings(own)
            jobs.append(Job(
                name=name,
                replicates=int(settings['REPLICATES']),
                parallel=settings.get('PARALLEL', 'false').strip().lower() == 'true',
            ))
        except (OSError, KeyError, ValueError) as exc:
            log(f"WARNING: {name}: cannot read REPLICATES from {own} ({exc}) - skipped.")
            skipped.append(name)
    return jobs


def start_job(job: Job) -> bool:
    """Start run.sh for the folder without waiting for it. Returns False if it could not be started."""
    env = dict(os.environ)
    # PARALLEL = true : the folder's replicates run at the same time, and the folder is started together with
    #                   the other PARALLEL folders.
    # PARALLEL = false: one folder after another, its replicates one after another.
    env['PARALLEL_REPLICATES'] = '1' if job.parallel else '0'
    args = ['bash', str(BASH_SCRIPT), str(job.replicates), job.name]

    log(f"===== {job.label}: starting ({job.replicates} replicate(s)) =====")
    try:
        # Own process group (see "clean stop" above). The terminal's Ctrl+C therefore no longer hits run.sh directly:
        # it is passed on, on purpose, by stop_jobs().
        job.proc = subprocess.Popen(args, cwd=MAIN_DIR, env=env, start_new_session=True)
    except OSError as exc:
        log(f"WARNING: {job.name}: could not start run.sh ({exc}).")
        job.exit_code = -1
        return False
    return True


def stop_jobs(jobs: List[Job], stop: StopRequest) -> None:
    """Stop the process groups of `jobs`, all of them at the same time: SIGINT, then SIGTERM, then SIGKILL.
    Each step ends when every group is gone, when its grace period is over, or when Ctrl+C is pressed again."""
    live = [j for j in jobs if j.group_alive()]
    for sig, grace in STOP_STEPS:
        live = [j for j in live if j.group_alive()]
        if not live:
            return
        log(f"Stopping {', '.join(j.name for j in live)}: sending {sig.name} (waiting up to {grace} s)...")
        for job in live:
            job.signal_group(sig)

        skippable = sig != signal.SIGKILL
        seen = stop.count
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and not (skippable and stop.count > seen):
            if not any(j.group_alive() for j in live):
                return
            time.sleep(0.1)

    for job in live:
        if job.group_alive():
            log(f"WARNING: {job.name}: some processes are still alive after SIGKILL (process group {job.proc.pid if job.proc is not None else 'unknown'}).")


def run_batch(batch: List[Job], stagger: float, stop: StopRequest) -> None:
    """Start the jobs of `batch` (`stagger` seconds apart) and wait until all have finished, or a stop is requested.
    If a stop was already requested nothing is started; every job that did not finish is marked as stopped."""
    pending = list(batch)
    running: List[Job] = []
    next_start = time.monotonic()

    while (pending or running) and not stop:
        if pending and time.monotonic() >= next_start:
            job = pending.pop(0)
            if start_job(job):
                running.append(job)
            next_start = time.monotonic() + stagger

        for job in list(running):
            code = None
            if job.proc is not None:
                code = job.proc.poll()
            if code is None:
                continue
            running.remove(job)
            job.exit_code = code
            if code == 0:
                log(f"===== {job.label}: done =====")
            else:
                log(f"WARNING: {job.name} finished with errors (exit code {code}).")

        if pending or running:
            time.sleep(POLL_SECONDS)

    if stop:
        stop_jobs(running, stop)
        for job in pending + running:
            job.stopped = True


def main() -> int:
    if not BASH_SCRIPT.is_file():
        print(f"ERROR: {BASH_SCRIPT} not found.", file=sys.stderr)
        return 2

    stop = StopRequest()
    stop.install()

    skipped: List[str] = []
    jobs = collect_jobs(skipped)

    serial = [j for j in jobs if not j.parallel]
    parallel = [j for j in jobs if j.parallel]
    for n, job in enumerate(serial, start=1):
        job.label = f"[{n}/{len(serial)}] {job.name}"
    for job in parallel:
        job.label = job.name

    # 1) PARALLEL = false folders: one after another
    for job in serial:
        run_batch([job], 0, stop)

    # 2) PARALLEL = true folders: all at once
    if parallel:
        if not stop:
            summary = ", ".join(f"{j.name}: {j.replicates} replicate(s)" for j in parallel)
            log(f"PARALLEL mode: starting {len(parallel)} folder(s) at once ({summary})")
        run_batch(parallel, START_STAGGER, stop)

    failed = skipped + [j.name for j in jobs if not j.stopped and j.exit_code not in (None, 0)]
    stopped = [j.name for j in jobs if j.stopped]
    if failed:
        log("Folders with errors: " + ", ".join(failed))
    if stopped:
        log("Stopped before finishing: " + ", ".join(stopped))
        return 130                          # 128 + SIGINT, the usual "interrupted" exit code
    return 0


if __name__ == "__main__":
    sys.exit(main())