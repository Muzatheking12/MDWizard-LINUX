#!/usr/bin/env bash
# Usage: ./run.sh <REPLICATES> <PDBFOLDER>
# Called by RUNMD.py. Activates the FD environment, then runs analysis.py once
# per replicate (1 .. REPLICATES). Each replicate runs in its own Python process
# and works in its own folder <PDBFOLDER>/replicate_<N>/.

# conda init
# conda activate mdwizard_server 

REPLICATES="${1:?Usage: run.sh <REPLICATES> <PDBFOLDER>}"
PDBFOLDER="${2:?Usage: run.sh <REPLICATES> <PDBFOLDER>}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FD_DIR="$SCRIPT_DIR/FD"

if [ ! -d "$SCRIPT_DIR/$PDBFOLDER" ]; then
    echo "ERROR: folder $SCRIPT_DIR/$PDBFOLDER not found." >&2
    exit 1
fi

# A: does FD_DIR exist and contain anything?
if [ -d "$FD_DIR" ] && [ -n "$(ls -A "$FD_DIR" 2>/dev/null)" ]; then
    # B: FD has data -> use its environment
    if [ ! -f "$FD_DIR/bin/activate" ]; then
        echo "ERROR: $FD_DIR has files but no bin/activate. Edit FD_DIR in this script." >&2
        exit 1
    fi

    source "$FD_DIR/bin/activate"
    cd "$SCRIPT_DIR"

    # OpenMM (pip build) looks for its platform plugins in a default folder that
    # does not exist here, so point it at the plugin folder inside FD. Without
    # this only the very slow "Reference" platform is available.
    export OPENMM_PLUGIN_DIR="${OPENMM_PLUGIN_DIR:-$FD_DIR/lib}"
else
    # C: FD is missing or empty -> fall back to the active conda environment
    if [ -z "${CONDA_PREFIX:-}" ]; then
        echo "ERROR: $FD_DIR is empty/missing and no conda environment is active (CONDA_PREFIX unset)." >&2
        exit 1
    fi
    export OPENMM_PLUGIN_DIR="$CONDA_PREFIX/lib/plugins"
fi

echo "OPENMM_PLUGIN_DIR=$OPENMM_PLUGIN_DIR"


# PARALLEL_REPLICATES=1 (set by RUNMD.py when PARALLEL = true in md_settings.txt)
# starts all replicates of this folder at the same time; otherwise they run one
# after another. Each replicate has its own folder, so they never share files.
FAILED=0
if [ "${PARALLEL_REPLICATES:-0}" = "1" ]; then
    PIDS=()
    for ((r = 1; r <= REPLICATES; r++)); do
        echo "===== $PDBFOLDER: starting replicate $r of $REPLICATES (parallel) ====="
        python analysis.py "$r" "$PDBFOLDER" > "$SCRIPT_DIR/$PDBFOLDER/replicate_${r}_console.txt" 2>&1 &
        PIDS+=($!)
        sleep 5      # stagger the starts a little
    done
    for pid in "${PIDS[@]}"; do
        wait "$pid" || FAILED=$((FAILED + 1))
    done
else
    for ((r = 1; r <= REPLICATES; r++)); do
        echo "===== $PDBFOLDER: replicate $r of $REPLICATES ====="
        if ! python analysis.py "$r" "$PDBFOLDER"; then
            echo "ERROR: replicate $r failed for $PDBFOLDER (continuing with the next one)." >&2
            FAILED=$((FAILED + 1))
        fi
    done
fi

if [ "$FAILED" -gt 0 ]; then
    echo "$FAILED of $REPLICATES replicate(s) failed for $PDBFOLDER." >&2
    exit 1
fi
