#!/bin/bash
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
. "${utils}/exit_portal.sh" "Recon UI"
source /venv/main/bin/activate
cd /workspace/new_container_arch/recon
pty python ui.py --run /workspace/runs/recon_v1 --cache /workspace/data/talkvid_recon_v1 --host 127.0.0.1 --port 17100 2>&1
