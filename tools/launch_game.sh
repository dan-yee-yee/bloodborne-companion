#!/bin/bash
# Launch the game with the companion's hooks on (chat, button input, quest events, warping).
# Usage: tools/launch_game.sh [--restart]     --restart  end a running game first
# Log: bloodborne_mac_port/out/macdata/game.log (includes "Frame stats" lines); frame times: perf.jsonl.
# Env: BB_GAME_DIR, BB_FPS_LIMIT (default 30), BB_VOLUME (default 1).
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE/bloodborne_mac_port" || exit 1
[ -z "${BB_GAME_DIR:-}" ] && [ -f "$HERE/.game_dir" ] && BB_GAME_DIR=$(cat "$HERE/.game_dir")   # saved by setup.sh
restart=0
for a in "$@"; do case $a in --restart) restart=1;; *) echo "unknown option $a"; exit 1;; esac; done
if pgrep -x bb-probe >/dev/null; then
  if [[ $restart != 1 ]]; then echo "game already running (use --restart)"; exit 1; fi
  pkill -x bb-probe; sleep 3; pkill -9 -x bb-probe; sleep 1
fi
mkdir -p out/macdata/chat
: > out/macdata/game.log
: > out/macdata/flag_events.jsonl  # event-flag log (BB_EVENT_FILE), read by tools/bbapi/server.py
: > out/macdata/bb_cmd.jsonl       # commands API -> game (BB_CMD_FILE), e.g. warp to a lamp
: > out/macdata/perf.jsonl         # frame-time log (BB_FRAME_LOG)
BB_FRAME_STATS=1 BB_FRAME_LOG=${BB_FRAME_LOG:-$PWD/out/macdata/perf.jsonl} \
BB_VOLUME=${BB_VOLUME:-1} \
BB_FPS_LIMIT=${BB_FPS_LIMIT:-30} \
BB_CHAT_DIR=$PWD/out/macdata/chat \
BB_PAD_FILE=$PWD/out/macdata/pad.txt \
BB_EVENT_FILE=${BB_EVENT_FILE:-$PWD/out/macdata/flag_events.jsonl} \
BB_CMD_FILE=${BB_CMD_FILE:-$PWD/out/macdata/bb_cmd.jsonl} \
BB_GAME_DIR=${BB_GAME_DIR:-$HOME/Bloodborne/CUSA03173} \
  nohup bash run.sh >> out/macdata/game.log 2>&1 < /dev/null &
disown
echo "launching; log: $PWD/out/macdata/game.log"
