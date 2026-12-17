#!/usr/bin/env bash
# Runs the real campaign_chain.sbatch against a local directory standing in for
# R2 and a stub trainer. Needs rclone and a python that can import
# campaign_runs.py; no GPU, no Slurm, no network. Takes about a minute.
#
#   bash scripts/dgx_portability/slurm/test_campaign_chain.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-$(command -v python3)}"
BOX="$(mktemp -d)"
trap 'rm -rf "$BOX"' EXIT
CLAIMS="$BOX/r2/claims"; HANDOVER="$BOX/r2/handover"
A5F8="A5_cross_modal_verification/multimodal_fusion_12lead"
failed=0
expect() {              # expect <label> <wanted> <got>
    if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: wanted '$2', got '$3'"; failed=1; fi
}
claim() { cut -d' ' -f1,2 "$CLAIMS/campaign_$1" 2>/dev/null; }

mkdir -p "$BOX/bin"
# A Windows python ends lines with \r\n, which bash would read into the names.
printf '#!/usr/bin/env bash\nset -o pipefail\n"%s" "$@" | tr -d "\\r"\n' "$PYTHON" > "$BOX/bin/python3"
printf '#!/usr/bin/env bash\nexec /usr/bin/sleep 2\n' > "$BOX/bin/sleep"     # the claim race window
chmod +x "$BOX/bin/"*

new_account() {         # a checkout with the real scripts and a stub trainer
    local root="$BOX/$1"
    mkdir -p "$root/ecg_env/bin" "$root/outputs/model_runs" "$root/scripts"
    : > "$root/ecg_env/bin/activate"
    cp -r "$REPO/scripts/dgx_portability" "$root/scripts/"
    mkdir -p "$root/scripts/phase2_tasks_benchmark_and_paper"
    cp -r "$REPO/scripts/phase2_tasks_benchmark_and_paper"/{_model_lib,_dataset_lib} \
        "$root/scripts/phase2_tasks_benchmark_and_paper/"
    cp -r "$REPO/config" "$root/"
    printf '#!/usr/bin/env bash\n' | tee "$root/scripts/dgx_portability/push_results.sh" \
        > "$root/scripts/dgx_portability/evict_data.sh"
    cat > "$root/scripts/dgx_portability/slurm/_campaign_body.sh" <<'STUB'
while read -r task tier seed config; do
    run="$RESULTS_ROOT/model_runs/$task/$tier/seed_$seed"
    grep -qs complete "$run/run_summary.json" && continue
    echo "TRAIN $CAMPAIGN $task/$tier $seed from=$(cat "$run/checkpoint_last.pt" 2>/dev/null || echo scratch)"
    [ -n "${BROKEN:-}" ] && exit 1
    mkdir -p "$run"; echo '{"status": "complete"}' > "$run/run_summary.json"
done < <(python3 "$PROJECT_ROOT/scripts/dgx_portability/campaign_runs.py" "$CAMPAIGN" ${TRIMODAL_UNIT:+--unit "$TRIMODAL_UNIT"})
exit 0
STUB
}
chain() {               # chain <account> <campaigns> [VAR=value ...] -> log on stdout
    local name="$1" campaigns="$2"; shift 2
    env PATH="$BOX/bin:$PATH" TRIMODAL_HOME="$BOX/$name" CLAIM_OWNER="$name" CAMPAIGNS="$campaigns" \
        R2_CLAIMS="$CLAIMS" R2_HANDOVER="$HANDOVER" DATA_ROOT="$BOX/$name/data/processed" "$@" \
        bash "$REPO/scripts/dgx_portability/slurm/campaign_chain.sbatch" 2>&1
}
reset() { rm -rf "$BOX/r2" "$BOX"/acct_*; mkdir -p "$CLAIMS" "$HANDOVER"; }

# 1. Split units are trained once each and marked done; a campaign still held
#    whole by another account is left alone.
reset; new_account acct_a
echo "hold hold x" > "$CLAIMS/campaign_13"; echo "acct_1 running x" > "$CLAIMS/campaign_8"
echo "acct_z running x" > "$CLAIMS/campaign_13__B5_contradiction_detection__multimodal_fusion_lead2"
out="$(chain acct_a "13:split 8:split")"
expect "split trains the 4 free units of 13" 12 "$(grep -c '^TRAIN 13 ' <<<"$out")"
expect "another account's unit is skipped" 0 "$(grep -c 'TRAIN 13 B5' <<<"$out")"
expect "whole-held campaign is skipped" 0 "$(grep -c '^TRAIN 8 ' <<<"$out")"
expect "finished unit is marked done" "acct_a done" "$(claim 13__A5_cross_modal_verification__multimodal_fusion_lead2)"
expect "a second link finds nothing to train" 0 "$(chain acct_a '13:split 8:split' | grep -c '^TRAIN')"

# 2. Handover into an account holding EMPTY run directories (account 2's case).
reset; new_account acct_b
mkdir -p "$BOX/acct_b/outputs/model_runs/$A5F8"/seed_{42,123,456}
parked="$HANDOVER/campaign_8_from_acct_1"
mkdir -p "$parked/model_runs/$A5F8"/seed_{42,123,456}
for s in 42 123; do echo '{"status": "complete"}' > "$parked/model_runs/$A5F8/seed_$s/run_summary.json"; done
echo "epoch7" > "$parked/model_runs/$A5F8/seed_456/checkpoint_last.pt"
echo "acct_1 running x" > "$CLAIMS/campaign_8"
expect "nothing moves before the handover" 0 "$(chain acct_b '8:split' | grep -c '^TRAIN')"
echo ok > "$parked/DONE"; echo "hold hold x" > "$CLAIMS/campaign_8"
out="$(chain acct_b "8:split")"
expect "finished runs are not retrained" "456 from=epoch7" "$(grep "TRAIN 8 $A5F8 " <<<"$out" | cut -d' ' -f4-)"
expect "units with nothing parked start fresh" 9 "$(grep -c '^TRAIN 8 .*from=scratch' <<<"$out" | awk '{print ($1 >= 9) ? 9 : $1}')"

# 3. A broken node takes at most two units, and waits before the next link.
reset; new_account acct_c
out="$(chain acct_c "13:split 8:split" BROKEN=1)"
expect "broken node claims two units only" 2 "$(ls "$CLAIMS" | wc -l | tr -d ' ')"
expect "broken node waits" 1 "$(grep -c 'waiting .*so an outage' <<<"$out")"

rm "$BOX/acct_c/scripts/dgx_portability/campaign_runs.py"
expect "unreadable run list waits too" 1 "$(chain acct_c '13:split' | grep -c 'waiting .*so an outage')"

# 4. Two chains at once: every unit of 13 and 8 trained by exactly one of them.
reset; new_account acct_d; new_account acct_e
chain acct_d "13:split 8:split" > "$BOX/d.log" & chain acct_e "13:split 8:split" > "$BOX/e.log" & wait
expect "two chains: 30 runs, none twice" "30 30" \
    "$(cat "$BOX/d.log" "$BOX/e.log" | grep -c '^TRAIN') $(cat "$BOX/d.log" "$BOX/e.log" | grep '^TRAIN' | sort -u | wc -l | tr -d ' ')"
expect "both chains did work" yes "$(grep -q '^TRAIN' "$BOX/d.log" && grep -q '^TRAIN' "$BOX/e.log" && echo yes)"

# 5. A plain campaign number still works as before.
reset; new_account acct_f
expect "whole campaign still runs" 18 "$(chain acct_f 12 | grep -c '^TRAIN 12 ')"
expect "whole campaign claim is marked done" "acct_f done" "$(claim 12)"

[ "$failed" -eq 0 ] && echo "campaign_chain test PASS"
exit "$failed"
