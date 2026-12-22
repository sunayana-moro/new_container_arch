#!/bin/bash
# Supervisor wrapper: build the talkvid face cache (once), then train / resume.
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
source /venv/main/bin/activate

CODE=/workspace/new_container_arch/recon
CACHE=/workspace/data/talkvid_recon_v1
RUN=/workspace/runs/recon_v1
MAX_ATTEMPTS=5
mkdir -p "$RUN"
n=$(( $(cat "$RUN/attempts" 2>/dev/null || echo 0) + 1 )); echo $n > "$RUN/attempts"
if [ "$n" -gt "$MAX_ATTEMPTS" ]; then
  echo "[pipeline] GIVING UP: $MAX_ATTEMPTS attempts used. Fix the error, delete $RUN/attempts, then: supervisorctl start recon_pipeline" | tee -a "$RUN/pipeline.log"
  exit 0   # exit 0 so supervisor does not restart it again
fi
echo "[pipeline] attempt $n/$MAX_ATTEMPTS at $(date -u +%FT%TZ)" | tee -a "$RUN/pipeline.log"

if [ ! -f "$CACHE/DONE" ]; then
  python -u "$CODE/build_cache.py" --out "$CACHE" --scan-frags 5000 2>&1 | tee -a "$RUN/pipeline.log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "[pipeline] CACHE BUILD FAILED rc=$rc" | tee -a "$RUN/pipeline.log"; exit 1; fi
fi
python -u "$CODE/train.py" --cache "$CACHE" --run-dir "$RUN" 2>&1 | tee -a "$RUN/pipeline.log"
rc=${PIPESTATUS[0]}
echo "[pipeline] train.py exited rc=$rc at $(date -u +%FT%TZ)" | tee -a "$RUN/pipeline.log"
exit $rc
