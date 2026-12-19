#!/usr/bin/env bash
# ExecStartPre for nano-embed.service: bring the model revision and the venv packages
# to the latest usable versions before the server starts. Throttled by a stamp file.
# Test model revisions offline before publication. Keep the whole prior venv
# for offline recovery, including dependencies pip may remove or add.
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1
set -a; . ./nano-embed.env || exit 1; set +a
PY=venv/bin/python
PIP="$PY -m pip --disable-pip-version-check --timeout 15 --retries 1"
INDEXES=(--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple)
STATE=state; mkdir -p "$STATE" || exit 1
STAMP=$STATE/last-check
INTERVAL=${NANO_EMBED_UPDATE_INTERVAL:-21600}
MODEL=voyageai/voyage-4-nano

# Version ceiling. The model ships its own modeling_qwen3_bidirectional.py (loaded via
# trust_remote_code) which calls transformers' create_causal_mask(input_embeds=, cache_position=)
# - the 4.x signature. transformers 5 renamed input_embeds -> inputs_embeds and dropped
# cache_position, so 5.x raises TypeError at the first forward. sentence-transformers 6
# requires transformers>=5, hence the same ceiling. Lift both once Voyage ships modeling
# code for transformers 5 - the model-revision WARNING below is the trigger to re-check.
WANT=(torch "sentence-transformers<6" "transformers<5" huggingface_hub)

log(){ echo "[nano-update] $*"; }

if [[ ! -e $STATE/installing && ${1:-} != --force && -f $STAMP ]]; then
  age=$(( $(date +%s) - $(stat -c %Y "$STAMP") ))
  (( age < INTERVAL )) && { log "checked $((age / 60)) min ago, skipping"; exit 0; }
fi

REFS=$HF_HOME/hub/models--${MODEL//\//--}/refs/main
LOCAL=$(cat "$REFS" 2>/dev/null || true)
selftest(){
  PYTHONWARNINGS=default HF_HUB_OFFLINE=1 "$1" server.py --selftest --revision "$2" > "$STATE/selftest.log" 2>&1
  local rc=$?
  grep -E 'Deprecat|FutureWarning' "$STATE/selftest.log" > "$STATE/deprecations.log"
  if [[ -s $STATE/deprecations.log ]]; then
    log "deprecations (state/deprecations.log):"; sed 's/^/[nano-update]   /' "$STATE/deprecations.log"
  fi
  (( rc == 0 )) || { log "selftest failed:"; tail -n 5 "$STATE/selftest.log" | sed 's/^/[nano-update]   /'; }
  return "$rc"
}

# Recover an interrupted install before consulting either network service.
PREVIOUS=$STATE/previous-venv
FAILED=$STATE/failed-venv
rollback(){
  [[ -n $LOCAL ]] || return 1
  if [[ -x $PREVIOUS/bin/python ]]; then
    if [[ -d venv ]]; then
      # Both environments still exist, so a failed copy is from an older rollback.
      rm -rf "$FAILED" && mv venv "$FAILED" || return 1
    fi
    mv "$PREVIOUS" venv || return 1
  else
    # Recovery may have completed both renames before the interruption.
    [[ ! -e $PREVIOUS && -d $FAILED && -x $PY ]] || return 1
  fi
  selftest "$PY" "$LOCAL" || return 1
  rm -f "$STATE/installing" || return 1
  rm -rf "$FAILED" || log "packages: deferring scratch cleanup until the next upgrade"
  log "packages: offline rollback verified"
}
if [[ -e $STATE/installing ]]; then
  rollback || { log "interrupted install, recovery failed"; exit 1; }
fi

start=$SECONDS
REMOTE=$(env -u HF_HUB_OFFLINE timeout 30 $PY -c "from huggingface_hub import HfApi; print(HfApi().model_info('$MODEL').sha)" 2>/dev/null)
if [[ ! $REMOTE =~ ^[0-9a-f]{40}$ ]]; then
  log "model: no valid remote revision, keeping cache"
elif [[ $REMOTE != "$LOCAL" ]]; then
  if env -u HF_HUB_OFFLINE timeout 600 $PY -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2])" "$MODEL" "$REMOTE" >/dev/null \
    && selftest "$PY" "$REMOTE" \
    && mkdir -p "$(dirname "$REFS")" && printf %s "$REMOTE" > "$REFS.tmp" && mv "$REFS.tmp" "$REFS"; then
    echo "$(date -Is) $LOCAL -> $REMOTE" >> "$STATE/revision-changes.log"
    log "model: tested and promoted $REMOTE, the daemon will refresh stored vectors"
    LOCAL=$REMOTE
  else
    rm -f "$REFS.tmp"
    log "model: candidate failed, verifying previous revision"
    [[ -n $LOCAL ]] && selftest "$PY" "$LOCAL" || exit 1
  fi
fi
log "model check took $((SECONDS-start))s"
[[ -n $LOCAL ]] || { log "no verified model revision available"; exit 1; }

start=$SECONDS
if ! plan=$($PIP install -U --dry-run "${INDEXES[@]}" "${WANT[@]}" 2>&1); then
  log "packages: index unreachable, keeping installed versions"
elif grep -q '^Would install' <<<"$plan"; then
  if rm -rf "$PREVIOUS" "$FAILED" && cp -a --reflink=auto venv "$PREVIOUS" \
    && selftest "$PREVIOUS/bin/python" "$LOCAL"; then
    touch "$STATE/installing" || exit 1
    if $PIP install -q -U "${INDEXES[@]}" "${WANT[@]}" && selftest "$PY" "$LOCAL"; then
      rm -f "$STATE/installing" || exit 1
      log "packages: upgraded, selftest ok"
    else
      rollback || { log "packages: rollback failed, refusing to start"; exit 1; }
    fi
  else
    log "packages: could not verify a rollback copy, skipping upgrade"
  fi
fi
log "package check took $((SECONDS-start))s"
touch "$STAMP"
