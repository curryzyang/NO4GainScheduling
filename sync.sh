#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${REMOTE_HOST:?Set REMOTE_HOST to the SSH destination}"
: "${REMOTE_DIR:?Set REMOTE_DIR to the remote project directory}"
LOCAL_RETURN="${LOCAL_RETURN:-../NO4GainScheduling-download}"
exclude_local=(--exclude='.git/' --exclude='.venv/' --exclude='.env' --exclude='.env.*')
case "${1:-}" in
    upload)
        ssh "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR'"
        rsync -avP "${exclude_local[@]}" --exclude='data/' --exclude='runs/' --exclude='results/' --exclude='logs/' \
            --exclude='exports/' --exclude='environment.json' --exclude='__pycache__/' \
            --exclude='.DS_Store' ./ "$REMOTE_HOST:$REMOTE_DIR/"
        ;;
    download|download-trajectories)
        mkdir -p "$LOCAL_RETURN"
        # Keep one element: macOS Bash 3.2 treats empty arrays as unset under -u.
        extra=(--exclude='*.npy')
        if [[ "$1" == "download" ]]; then
            extra+=(--exclude='trajectory.npz' --exclude='trajectory.csv')
        fi
        rsync -avP "${exclude_local[@]}" --backup --backup-dir="$(cd "$LOCAL_RETURN" && pwd)/transfer_backups/$(date +%Y%m%d_%H%M%S)" \
            --exclude='exports/' --exclude='__pycache__/' --exclude='.DS_Store' "${extra[@]}" \
            "$REMOTE_HOST:$REMOTE_DIR/" "$LOCAL_RETURN/"
        echo "Returned code, checkpoints, logs, plots, curve/profile data, events, records and splits."
        echo "Replaced local files are retained under $LOCAL_RETURN/transfer_backups."
        ;;
    *) echo "Usage: bash sync.sh {upload|download|download-trajectories}" >&2; exit 2 ;;
esac
