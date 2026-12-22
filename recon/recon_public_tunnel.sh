#!/bin/bash
# Public, token-free Cloudflare quick tunnel to the read-only dashboard ONLY (127.0.0.1:17100).
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
exec /opt/instance-tools/bin/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:17100 2>&1 | tee -a /workspace/runs/recon_public_tunnel.log
