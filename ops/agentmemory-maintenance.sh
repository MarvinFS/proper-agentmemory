#!/usr/bin/env bash
# agentmemory-maintenance - maintenance calls to the local daemon. Two steps
# exist:
#
#   backup  POST /agentmemory/backup: a VACUUM INTO snapshot on the daemon's own connection
#           (integrity-checked, row counts compared, renamed over
#           agentmemory-snapshot.sqlite). It is synchronous and holds the
#           event loop while it runs, so readyz goes unanswered meanwhile. The
#           next backup replaces the current snapshot.
#   forget  mem::auto-forget: the weekly prune (replaced memories, memories and
#           lessons unused for AGENTMEMORY_IDLE_DAYS). Its body is {}, a real
#           run, not a dry run.
#
# agentmemory-backup.service runs STEPS=backup nightly;
# agentmemory-forget.service runs STEPS=backup,forget weekly.
#
# One run at a time: a second run (the weekly forget meeting a slow nightly
# backup) finds the lock taken and exits 3. A failed step ends the run with
# rc=1 and nothing after it is dispatched.
set -uo pipefail

BASE="${AGENTMEMORY_BASE:-http://127.0.0.1:3111/agentmemory}"  # the daemon's port, not the proxy: no proxy timeout
SECRET_FILE="${AGENTMEMORY_SECRET_FILE:-/etc/agentmemory/auth-secret}"  # env-style: AGENTMEMORY_SECRET=...
LOCK="${AGENTMEMORY_MAINTENANCE_LOCK:-/run/agentmemory-maintenance.lock}"
LOG="${AGENTMEMORY_MAINTENANCE_LOG:-/var/log/agentmemory-maintenance.log}"
STEPS="${AGENTMEMORY_MAINTENANCE_STEPS:-backup}"  # comma list of backup, forget; run in order, stopping at the first failure
READY_WAIT=900     # a boot rebuilds BM25 and hydrates vectors first; readyz is 503 meanwhile
RUN_TIMEOUT=300    # per call

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
readyz() { curl -s -m 5 -o /dev/null -w '%{http_code}' "$BASE/readyz"; }
# Parsed, not sourced: the file belongs to the daemon user and this runs as root.
secret() { sed -n 's/^\(export \)\{0,1\}AGENTMEMORY_SECRET=//p' "$SECRET_FILE" 2>/dev/null | head -n 1 | sed 's/^"\(.*\)"$/\1/'; }
# The bearer header reaches curl as a config on stdin, never on a command line.
# The body lands in a file and the HTTP status is the function's stdout (a
# `$(...)` capture is a subshell, a variable set inside it would be lost); the
# exit status is curl's, so a transfer that broke after the status line fails too.
call() {  # call <path> <json> <bodyfile>: prints the HTTP status, 000 on a transport failure
  printf 'header = "Authorization: Bearer %s"\n' "$(secret)" |
    curl -s -m "$RUN_TIMEOUT" -K - -H "content-type: application/json" -X POST -d "$2" \
      -o "$3" -w '%{http_code}' "$BASE$1"
}

case "$(secret)" in
  "") log "ERROR no AGENTMEMORY_SECRET in $SECRET_FILE; not running"; exit 2 ;;
  *[\"\\]*) log "ERROR the secret contains a quote or backslash, which curl's config syntax cannot carry; not running"; exit 2 ;;
esac
if ! [[ "$STEPS" =~ ^(backup|forget)(,(backup|forget))*$ ]]; then
  log "ERROR AGENTMEMORY_MAINTENANCE_STEPS='$STEPS' is not a comma list of backup, forget; not running"; exit 2
fi
IFS=, read -ra STEP_LIST <<<"$STEPS"
BODY=$(mktemp) || { log "ERROR mktemp failed; not running"; exit 2; }
trap 'rm -f "$BODY"' EXIT

deadline=$(( $(date +%s) + READY_WAIT ))
until [ "$(readyz)" = 200 ]; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    log "ERROR readyz is not 200 after ${READY_WAIT}s; not running"
    exit 1
  fi
  sleep 15
done
exec 9>"$LOCK"
if ! flock -n 9; then
  log "ERROR another maintenance run holds $LOCK; not running"
  exit 3
fi
log "start; steps=$STEPS"

code=""
step() {  # step <label> <path> <json> <log chars>: sets $code, true on HTTP 200
  local t0; t0=$(date +%s)
  code=$(call "$2" "$3" "$BODY") || code=000
  log "$1 http=$code in $(( $(date +%s) - t0 ))s: $(head -c "$4" "$BODY")"
  [ "$code" = 200 ]
}
rc=0
for s in "${STEP_LIST[@]}"; do
  case "$s" in
    backup) step backup /backup '{}' 400 ;;
    forget) step auto-forget /auto-forget '{}' 600 ;;
  esac && continue
  rc=1
  break
done

log "done; readyz=$(readyz); rc=$rc"
exit $rc
