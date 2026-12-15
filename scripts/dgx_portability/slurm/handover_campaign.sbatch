#!/usr/bin/env bash
#SBATCH --job-name=trimodal_handover
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=trimodal_handover_%j.out
#SBATCH --error=trimodal_handover_%j.err
#
# Park one campaign in R2 so another account's chain can take it over, before
# this account goes away (account 1 expires 2026-12-31: decision 31):
#
#   sbatch --partition=cpu_student --begin=2026-12-29T06:00:00 \
#          --export=ALL,CAMPAIGN=8,STOP_JOBS=trimodal_chain_a1 \
#          scripts/dgx_portability/slurm/handover_campaign.sbatch
#
# 1. Cancels this account's jobs named STOP_JOBS (pending links first, so none
#    starts while the running one stops). Training checkpoints are written
#    periodically, so at most the work since the last one is lost.
# 2. Pushes finished results.
# 3. Copies every run directory of the campaign -- finished ones too, because a
#    chain decides "complete" from local run_summary.json files -- to
#    handover/campaign_<n>_from_<user>/model_runs, and checks each copy.
# 4. Writes a DONE marker there, then sets the claim to `hold`.
# The first chain link to reach the campaign then claims it and, through
# restore_handover in campaign_chain.sbatch, copies those directories in before
# training, so every run resumes where this account stopped it.
set -uo pipefail

: "${CAMPAIGN:?set CAMPAIGN=<n>}"
export PROJECT_ROOT="${TRIMODAL_HOME:-$HOME/se23ucse027}"
HERE="$PROJECT_ROOT/scripts/dgx_portability"
cd "$PROJECT_ROOT"

# shellcheck disable=SC1091
. "$PROJECT_ROOT/ecg_env/bin/activate"
export R2_RESULTS="${R2_RESULTS:-r2-results:trimodal-results}"
# shellcheck source=../campaigns.sh
. "$HERE/campaigns.sh"
set +e
resolve_rclone || { log "no rclone: cannot hand over"; exit 1; }

ME="${CLAIM_OWNER:-$(id -un)}"
CLAIMS="${R2_CLAIMS:-r2-results:trimodal-results/claims}"
DEST="${R2_HANDOVER:-r2-results:trimodal-results/handover}/campaign_${CAMPAIGN}_from_${ME}"

stop_jobs() {
    local user pending running
    user="$(id -un)"
    pending="$(squeue -h -u "$user" -n "$STOP_JOBS" -t PENDING -o %i)"
    [ -n "$pending" ] && scancel $pending
    running="$(squeue -h -u "$user" -n "$STOP_JOBS" -o %i)"
    [ -z "$running" ] && return 0
    log "cancelling $STOP_JOBS: $running"
    scancel $running
    for _ in $(seq 40); do
        [ -z "$(squeue -h -u "$user" -n "$STOP_JOBS" -o %i)" ] && return 0
        sleep 15
    done
    log "$STOP_JOBS still listed after 10 min"
    return 1
}

log "=== handover of campaign $CAMPAIGN to $DEST, job ${SLURM_JOB_ID:-none} ==="
if [ -n "${STOP_JOBS:-}" ]; then
    stop_jobs || { log "could not stop $STOP_JOBS: claim left as it is"; exit 1; }
fi
"$HERE/push_results.sh" || log "push reported a problem; parking the run directories anyway"

parked=0
failed=0
while read -r task tier seed config; do
    [ -n "${task:-}" ] || continue
    src="$RESULTS_ROOT/model_runs/$task/$tier/seed_$seed"
    [ -d "$src" ] || continue
    dst="$DEST/model_runs/$task/$tier/seed_$seed"
    if "$RCLONE" copy --checksum "$src" "$dst" && "$RCLONE" check --one-way "$src" "$dst"; then
        parked=$((parked + 1))
        log "parked $task/$tier/seed_$seed"
    else
        failed=$((failed + 1))
        log "FAILED to park $task/$tier/seed_$seed"
    fi
done < <(python3 "$HERE/campaign_runs.py" "$CAMPAIGN")

if [ "$failed" -ne 0 ] || [ "$parked" -eq 0 ]; then
    log "handover incomplete ($parked parked, $failed failed): no DONE marker, claim left as it is"
    exit 1
fi
printf '%s %s parked %s run directories\n' "$ME" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$parked" \
    | "$RCLONE" rcat --s3-no-check-bucket "$DEST/DONE" || { log "could not write DONE marker"; exit 1; }
printf 'hold hold %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    | "$RCLONE" rcat --s3-no-check-bucket "$CLAIMS/campaign_$CAMPAIGN" || { log "could not release the claim"; exit 1; }
log "=== campaign $CAMPAIGN handed over: $parked run directories in $DEST, claim set to hold ==="
