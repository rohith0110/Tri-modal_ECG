#!/usr/bin/env bash
#SBATCH --job-name=trimodal_chain
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@300
#SBATCH --output=trimodal_chain_%j.out
#SBATCH --error=trimodal_chain_%j.err
#
# Several campaigns, one after another, in one job -- and safe to submit more
# than once. This is what runs when nobody is on campus to submit the next
# campaign by hand:
#
#   sbatch --partition=gpu_student --gres=gpu:a100_4g.20gb:1 \
#          --export=ALL,CAMPAIGNS="10 4 13 8 7 3 15 12 9 6 5" campaign_chain.sbatch
#   sbatch --dependency=afterany:<that job> ...the same line...      # link 2
#
# Order is longest first (user, 2026-10-30): with only two GPUs, a 20-day
# campaign left for last runs on one account while the other sits idle.
# Campaigns already running go first so their owner resumes them before
# claiming anything new.
#
# BOTH accounts submit the same CAMPAIGNS list: each campaign is claimed in R2
# by whichever account reaches it first with room for it (see "claims" below).
# `<n>:split` in CAMPAIGNS shares one campaign between GPUs (decision 32): the
# chain claims its units -- one task and arch tier, three seeds -- one by one,
# so a chain that runs out of work helps with the long campaigns instead of
# burning its remaining links in seconds:
#
#   CAMPAIGNS="12 13:split 8:split"
#
# 11 and 14 (final evals) are left out on purpose -- they need every other
# campaign's evals finished and account 2's results merged into the root
# first (merge_acct2_results.py), so they are submitted by hand.
#
# Each link walks CAMPAIGNS in order. A campaign whose runs are all complete is
# skipped before a byte is staged; otherwise `_campaign_body.sh` runs it, which
# itself skips finished runs and resumes an interrupted one from its checkpoint.
# So a link that starts after a 7-day TIMEOUT picks up where the last one
# stopped, and a link that starts after everything finished exits in seconds.
#
# No --partition, --gres or --nodelist here: pass them on the command line. No
# node is pinned on purpose -- two accounts run chains at once, and letting
# Slurm place each job on whichever node has a free slice is what keeps them
# from queueing behind each other.
#
# Between campaigns the finished one's data is evicted (after its results are
# pushed -- evict_data.sh refuses otherwise), because the next one is sized
# against the quota on its own.
set -uo pipefail

: "${CAMPAIGNS:?set CAMPAIGNS=\"<n> <n> ...\"}"
export PROJECT_ROOT="${TRIMODAL_HOME:-$HOME/se23ucse027}"
HERE="$PROJECT_ROOT/scripts/dgx_portability"
cd "$PROJECT_ROOT"

# shellcheck disable=SC1091
. "$PROJECT_ROOT/ecg_env/bin/activate"
# campaigns.sh defaults R2_RESULTS to `r2:trimodal-results`, and `r2` on the DGX
# is the READ-ONLY data token: every push fails with "is a file not a directory",
# and the evals this chain submits inherit the same value. Chain 27480 pushed
# nothing for a week this way. An `.account_env` still wins (campaigns.sh
# sources it after this line).
export R2_RESULTS="${R2_RESULTS:-r2-results:trimodal-results}"
# shellcheck source=../campaigns.sh
. "$HERE/campaigns.sh"
set +e                      # campaigns.sh turns -e on; one campaign failing must not end the chain

# ---- claims: which account runs which campaign -----------------------------
# Campaigns are taken on availability, not assigned up front (user, 2026-10-27).
# Both accounts' chains walk the SAME list; before starting a campaign a chain
# claims it with a small file in R2, and the other account skips anything the
# first has claimed. A claim is for the campaign's whole life -- two accounts
# training one campaign would both write model_runs/<task>/<tier>/seed_<n>.
# Claims sit at one fixed path, NOT under an account's own R2_RESULTS prefix,
# so both accounts read the same files. Line format: `<user> <state> <utc>`,
# state `running` or `done`. Unreadable claims (R2 down) mean: run only what
# this account already owned, never take something new.
# CLAIM_OWNER (from an `.account_env`) names a claimant other than the user: an
# account with 2 GPUs runs two chains from two checkouts, and under one name
# both would treat the other's campaign as their own and train it twice.
CLAIMS="${R2_CLAIMS:-r2-results:trimodal-results/claims}"
ME="${CLAIM_OWNER:-$(id -un)}"
resolve_rclone || { log "no rclone: cannot read claims"; exit 1; }
claim_read() {          # prints "<user> <state>" or nothing; exit 1 if R2 unreadable
    local listing
    listing="$("$RCLONE" lsf "$CLAIMS/" 2>/dev/null)" || return 1
    printf '%s\n' "$listing" | grep -qx "campaign_$1" || return 0
    "$RCLONE" cat "$CLAIMS/campaign_$1" 2>/dev/null | awk 'NR==1 { print $1, $2 }'
}
claim_write() {         # claim_write <n> <state>
    printf '%s %s %s\n' "$ME" "$2" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        | "$RCLONE" rcat --s3-no-check-bucket "$CLAIMS/campaign_$1"
}
# campaign_started_here <n> [<task>/<tier>] -- true when any run has work on
# this account: a checkpoint or a summary. A bare directory is not work; account
# 2 holds empty ones for campaign 8, and counting them made restore_handover
# skip the copy, which would have retrained account 1's finished runs.
campaign_started_here() {
    local task tier seed config run
    while read -r task tier seed config; do
        [ -n "${task:-}" ] || continue
        run="$RESULTS_ROOT/model_runs/$task/$tier/seed_$seed"
        if [ -s "$run/checkpoint_last.pt" ] || [ -s "$run/run_summary.json" ]; then return 0; fi
    done < <(python3 "$PROJECT_ROOT/scripts/dgx_portability/campaign_runs.py" "$1" ${2:+--unit "$2"})
    return 1
}
# `<n>:split` becomes `<n>:<task>/<tier>` for each unit, in training order.
expand_campaigns() {
    local entry rc=0
    for entry in $1; do
        case "$entry" in
            *:split) python3 "$PROJECT_ROOT/scripts/dgx_portability/campaign_runs.py" "${entry%:split}" \
                         | awk -v n="${entry%:split}" '!seen[$1 "/" $2]++ { print n ":" $1 "/" $2 }' || rc=1 ;;
            *) printf '%s\n' "$entry" ;;
        esac
    done
    return "$rc"
}
# Data a campaign must hold at once: the train phase plus, unless it is
# on_demand, the test split staged beside it (see _campaign_body.sh).
campaign_peak_gb() {
    local train test=0
    train="$(campaign_phase_gb "$1" "$(
        [ "$(campaign_val_mode "$1")" = "on_demand" ] && echo train_only || echo train)")"
    [ "$(campaign_val_mode "$1")" = "on_demand" ] || test="$(campaign_test_gb "$1")"
    awk -v a="$train" -v b="$test" 'BEGIN { printf "%.1f", a + b }'
}
# A campaign parked by handover_campaign.sbatch (its account going away) is
# copied in once, before this account first trains it, so its runs resume
# instead of restarting. Only a finished parking (DONE marker) is used. A
# campaign this account has already started needs nothing -- unless a restore
# of it was interrupted (`.handover_restoring_*` left behind), which is retried.
# `.handover_restored_*` stops a later link copying old checkpoints back over
# runs that have moved on. Returns 1 when R2 cannot be read or the copy fails.
HANDOVER="${R2_HANDOVER:-r2-results:trimodal-results/handover}"
# With a unit, only that unit's run directories are copied, each with its own
# marker, because another account may own the campaign's other units.
restore_handover() {
    local listing dir sub="" tag=""
    if [ -n "${2:-}" ]; then sub="/$2"; tag="__${2//\//__}"; fi
    if campaign_started_here "$1" "${2:-}" \
        && ! compgen -G "$RESULTS_ROOT/.handover_restoring_campaign_$1_from_*$tag" >/dev/null; then
        return 0
    fi
    listing="$("$RCLONE" lsf --dirs-only "$HANDOVER/" 2>/dev/null)" || return 1
    for dir in $(printf '%s\n' "$listing" | grep "^campaign_$1_from_"); do
        dir="${dir%/}"
        [ -e "$RESULTS_ROOT/.handover_restored_$dir$tag" ] && continue
        "$RCLONE" lsf "$HANDOVER/$dir/" 2>/dev/null | grep -qx DONE || continue
        # Nothing parked for this unit: it starts fresh.
        if [ -n "$sub" ] && [ -z "$("$RCLONE" lsf "$HANDOVER/$dir/model_runs$sub/" 2>/dev/null)" ]; then continue; fi
        log "restoring handover $dir$sub into $RESULTS_ROOT/model_runs"
        touch "$RESULTS_ROOT/.handover_restoring_$dir$tag"
        "$RCLONE" copy --checksum --ignore-existing "$HANDOVER/$dir/model_runs$sub" "$RESULTS_ROOT/model_runs$sub" || return 1
        "$RCLONE" check --one-way "$HANDOVER/$dir/model_runs$sub" "$RESULTS_ROOT/model_runs$sub" || return 1
        mv "$RESULTS_ROOT/.handover_restoring_$dir$tag" "$RESULTS_ROOT/.handover_restored_$dir$tag"
    done
    return 0
}

log "=== chain [$CAMPAIGNS] on $(hostname), job ${SLURM_JOB_ID:-none}, account $ME ==="
overall=0
failures=0
entries="$(expand_campaigns "$CAMPAIGNS")" || { log "could not list the units of [$CAMPAIGNS]"; overall=1; }
for entry in $entries; do
    # A chain on a broken node would otherwise claim every free unit, fail each
    # in minutes, and keep them all from the healthy chains.
    if [ "$failures" -ge 2 ]; then
        log "=== $failures campaigns or units did not complete in this job: not taking more ==="
        break
    fi
    campaign="${entry%%:*}"     # the number: sizes, staging, run list
    unit=""                     # <task>/<tier>, or empty for the whole campaign
    key="$campaign"             # names the claim file
    if [ "$entry" != "$campaign" ]; then
        unit="${entry#*:}"
        key="${campaign}__${unit//\//__}"
        # Units are free only once nobody holds the campaign as a whole.
        if ! parent="$(claim_read "$campaign")"; then
            parent="unknown unknown"
        fi
        case "$parent" in
            ""|"hold "*|"unknown "*) ;;
            *) log "=== campaign $entry: whole campaign held (${parent}), skipping ==="; continue ;;
        esac
    fi
    if ! claim="$(claim_read "$key")"; then
        claim="unknown unknown"
        log "claims unreadable in $CLAIMS -- campaign $entry only if this account already has runs of it"
    fi
    owner="${claim%% *}"; state="${claim##* }"
    # A `hold` claim parks a campaign away from chain links still running the
    # OLD walk order (sbatch keeps the script and CAMPAIGNS it was submitted
    # with). Links on this script treat it as unclaimed and overwrite it.
    if [ "$owner" = "hold" ]; then owner=""; state=""; fi
    if [ "$state" = "done" ]; then
        log "=== campaign $entry: done (claim by $owner), skipping ==="
        continue
    fi
    if [ -n "$owner" ] && [ "$owner" != "$ME" ] && [ "$owner" != "unknown" ]; then
        log "=== campaign $entry: claimed by $owner, skipping ==="
        continue
    fi
    if campaign_complete "$campaign" "$unit"; then
        log "=== campaign $entry: every run is complete, skipping ==="
        [ "$owner" = "$ME" ] && claim_write "$key" done
        continue
    fi
    if [ "$owner" = "unknown" ]; then
        if ! campaign_started_here "$campaign" "$unit"; then
            log "=== campaign $entry: claims unreadable and no run of it here, skipping ==="
            overall=1
            continue
        fi
        owner="$ME"           # ours already; carry on without touching the claim
    fi
    # Start every campaign from an empty data root. The quota gate adds the
    # campaign's residency to what is already on disk, so data left behind by
    # the previous campaign -- or by this same campaign's previous link -- is
    # counted twice and the gate refuses (session 17). Inputs are re-fetchable;
    # results are pushed first, and evict_data.sh refuses while any prediction
    # file is newer than the last successful push.
    "$HERE/push_results.sh" || log "push reported a problem before campaign $entry"
    "$HERE/evict_data.sh" --all || log "eviction refused or failed; campaign $entry's quota gate decides"
    # Take a new campaign only if it fits THIS account's ceiling with the disk
    # as it is now (base: venv, cache, outputs). A claim on something that
    # cannot stage would hold it away from the account that could run it.
    # CLAIM_HEADROOM_GB is room for the run's own checkpoints and logs on top of
    # the staged data: campaign 7 fits account 1's gate with 0.8 GiB to spare,
    # less than two fusion checkpoints.
    if [ "$owner" != "$ME" ]; then
        peak="$(awk -v p="$(campaign_peak_gb "$campaign")" -v h="${CLAIM_HEADROOM_GB:-2}" \
                'BEGIN { printf "%.1f", p + h }')"
        if ! will_fit "$peak"; then
            log "=== campaign $entry: needs ${peak} GB, does not fit here ($(used_gb) GiB used, ceiling ${QUOTA_CEILING_GB}), leaving it ==="
            continue
        fi
        claim_write "$key" running || { log "could not write claim for $entry, skipping"; overall=1; continue; }
        # Two chains reaching the same free campaign within seconds: the later
        # write wins, and the earlier one sees that and stands down.
        sleep 20
        if [ "$(claim_read "$key" | cut -d' ' -f1)" != "$ME" ]; then
            log "=== campaign $entry: lost the claim race, skipping ==="
            continue
        fi
        log "=== campaign $entry: claimed by $ME ==="
    fi
    if ! restore_handover "$campaign" "$unit"; then
        log "=== campaign $entry: handover restore failed, leaving it for a later link ==="
        overall=1
        failures=$((failures + 1))
        continue
    fi
    # The body is written to be sourced by a one-campaign sbatch file and ends
    # in `exit`, so it gets a subshell of its own.
    ( export CAMPAIGN="$campaign" TRIMODAL_UNIT="$unit"; . "$HERE/slurm/_campaign_body.sh" )
    rc=$?
    if campaign_complete "$campaign" "$unit"; then
        log "=== campaign $entry: complete (body exit $rc) ==="
        claim_write "$key" done || log "could not mark campaign $entry done in $CLAIMS"
    else
        log "=== campaign $entry: NOT complete (body exit $rc) -- moving on; a later link retries it ==="
        overall=1
        failures=$((failures + 1))
    fi
done
# The next link starts the moment this one ends. If R2 or the node is down, a
# whole queue of links would fail one after another within minutes, so a job
# that failed quickly waits before it lets the next one go.
if [ "$overall" -ne 0 ] && [ "$SECONDS" -lt 3600 ]; then
    log "failed after ${SECONDS}s: waiting ${QUICK_FAIL_WAIT_S:-7200}s so an outage does not use up every link"
    sleep "${QUICK_FAIL_WAIT_S:-7200}"
fi
log "=== chain [$CAMPAIGNS] finished, status $overall. Used: $(used_gb) GB ==="
exit "$overall"
