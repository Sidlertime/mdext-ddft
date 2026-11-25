#!/bin/bash
# Langevin MD reference trajectories for the underdamped DDFT data.
#
# Usage:  ./run_collection.sh <potential> [<potential> ...]
#   gaussian      built-in Gaussian potential of lj.py (U0=5, mu=5, sigma=2)
#   <name>        tabulated potential <name>.h5 in this folder, e.g.
#                 3a-3d (from Ram et al. 2025, arXiv:2505.09543) or
#                 mg1, mg2, s1, s2, s3, gausin1 (create with: python potentials.py)
#
# Settings (environment variables; defaults = the corrected protocol of v2.0):
#   TRIALS=500        independent trials averaged per potential (trial i uses seed i+1)
#   CHUNKS=1          split the trials over this many parallel processes (one core each)
#   T=2.0             temperature
#   TDAMP=10          Langevin damping time during the collection, friction gamma = 1/TDAMP (gamma = 0.1)
#   TDAMP_EQUIL=0.1   damping time during the equilibration (strong thermostat, the minimised start
#                     is far below T); empty = TDAMP, the protocol of the report data (too cold)
#   SAMPLE_FORCES=1   also sample the internal force density fz_int and the kinetic stress kzz
#   EQUIL=200         equilibration cycles without potential (2 tau)
#   COLLECT=400       collection cycles = saved frames, 0.01 tau apart (4 tau)
#   DR=0.03125        density grid spacing (sigma/32)
#   TAG=ref           run name; the average goes to results/<date>_<TAG>_<potential>/avg_<TRIALS>
#
# Examples: CHUNKS=4 ./run_collection.sh s1 s2 mg2 gausin1
#           TRIALS=2000 CHUNKS=8 ./run_collection.sh 3a
#           TDAMP=20 TAG=ref_gamma005 ./run_collection.sh gaussian   # gamma = 0.05

set -e
cd "$(dirname "$0")"

if [ "$#" -eq 0 ]; then
    sed -n '2,27p' "$0"
    exit 1
fi

TRIALS=${TRIALS:-500}
CHUNKS=${CHUNKS:-1}
T=${T:-2.0}
TDAMP=${TDAMP:-10}
TDAMP_EQUIL=${TDAMP_EQUIL-0.1}
SAMPLE_FORCES=${SAMPLE_FORCES:-1}
EQUIL=${EQUIL:-200}
COLLECT=${COLLECT:-400}
DR=${DR:-0.03125}
TAG=${TAG:-ref}

if (( TRIALS % CHUNKS != 0 )); then
    echo "Error: TRIALS ($TRIALS) must be a multiple of CHUNKS ($CHUNKS)" >&2
    exit 1
fi
PER_CHUNK=$(( TRIALS / CHUNKS ))
EXTRA=()
[ -n "$TDAMP_EQUIL" ] && EXTRA+=(--Tdamp_equil "$TDAMP_EQUIL")
[ "$SAMPLE_FORCES" = 1 ] && EXTRA+=(--sample_forces)
mkdir -p logs

for pot in "$@"; do
    POT_ARGS=()
    if [ "$pot" != "gaussian" ]; then
        # lj.py silently falls back to the Gaussian potential if the file is missing
        if [ ! -f "${pot}.h5" ]; then
            echo "Error: ${pot}.h5 not found (create it with: python potentials.py ${pot})" >&2
            exit 1
        fi
        POT_ARGS=(--h5_file "${pot}.h5")
    fi

    echo "=== ${pot}: trials=${TRIALS} in ${CHUNKS} chunk(s), T=${T}, Tdamp=${TDAMP}, Tdamp_equil=${TDAMP_EQUIL:-none}"
    for (( c = 0; c < CHUNKS; c++ )); do
        python lj.py \
            --run_id "${TAG}_${pot}_c${c}" \
            --integrator langevin \
            --T "${T}" \
            --dr "${DR}" \
            --trials "${PER_CHUNK}" \
            --seed_offset $(( c * PER_CHUNK )) \
            --equilibration_steps "${EQUIL}" \
            --collection_steps "${COLLECT}" \
            --Tdamp "${TDAMP}" \
            "${EXTRA[@]}" "${POT_ARGS[@]}" > "logs/${TAG}_${pot}_c${c}.log" 2>&1 &
    done
    wait
    # newest run folder of each chunk (lj.py appends _langevin_NN)
    RUNS=()
    for (( c = 0; c < CHUNKS; c++ )); do
        RUNS+=("$(ls -td results/*_"${TAG}_${pot}_c${c}"_langevin_* | head -1)")
    done
    python average_chunks.py --out "results/$(date +%Y-%m-%d)_${TAG}_${pot}/avg_${TRIALS}" "${RUNS[@]}"
done

echo "All simulations completed."
