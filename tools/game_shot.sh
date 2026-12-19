#!/bin/bash
# Screenshot the Bloodborne game window (bbgpu-host) to a PNG.
# Usage: tools/game_shot.sh out.png [--pid P] [--game]   (or env BB_PID=P: the window of that instance's bb-probe)
# Without a pid: the first bbgpu window (old behaviour). Needs Screen Recording permission for this shell's app.
# --game: the canonical picture only (no shadow, no title bar, no letterbox), exactly 1920x1080 (tools/bbapi/gamescreen.py).
OUT=/tmp/bb_game.png; PID=${BB_PID:-}; GAME=0
while [[ $# -gt 0 ]]; do case $1 in --pid) PID=$2; shift 2;; --pid=*) PID=${1#--pid=}; shift;; --game) GAME=1; shift;; *) OUT=$1; shift;; esac; done
OWNERS=""
# no pid: the main game (the bb-probe that is not a tools/inst.sh copy), so a running instance can't steal the shot
if [[ -z $PID ]]; then
  PID=$(pgrep -fl '^out/bb-probe' | grep -v '/out/inst/' | head -1 | cut -d' ' -f1)
fi
if [[ -n $PID ]]; then
  # the window belongs to the GPU host process that bb-probe spawns (a descendant, comm bbgpu-host*)
  todo="$PID"
  while [[ -n $todo ]]; do
    next=""
    for p in $todo; do
      for c in $(pgrep -P "$p"); do next="$next $c"; ps -p "$c" -o comm= | grep -q bbgpu && OWNERS="$OWNERS $c"; done
    done
    todo=$next
  done
  [[ -n $OWNERS ]] || { echo "no bbgpu-host process under pid $PID" >&2; exit 1; }
fi
# prints "ID WIDTH_PT HEIGHT_PT FULLSCREEN(0|1)" for the chosen window
INFO=$(BB_OWNERS="$OWNERS" swift -e '
import CoreGraphics
import Foundation
let want = Set((ProcessInfo.processInfo.environment["BB_OWNERS"] ?? "").split(separator: " ").compactMap { Int($0) })
let l = CGWindowListCopyWindowInfo([.optionAll], kCGNullWindowID) as! [[String: Any]]
var nd: UInt32 = 0
var ids = [CGDirectDisplayID](repeating: 0, count: 32)
CGGetActiveDisplayList(32, &ids, &nd)
let displays = ids.prefix(Int(nd)).map { CGDisplayBounds($0) }
// largest on-screen window first (a hidden 500x500 helper window made captures fail, 2026-12-10)
var c: [(Bool, Double, String)] = []
for w in l { let o = (w["kCGWindowOwnerName"] as? String) ?? ""
 let pid = (w["kCGWindowOwnerPID"] as? Int) ?? -1
 if o.contains("bbgpu") && (want.isEmpty || want.contains(pid)) { let b = w["kCGWindowBounds"] as! [String: Any]
  let h = b["Height"] as! Double, wd = b["Width"] as! Double
  let r = CGRect(x: b["X"] as! Double, y: b["Y"] as! Double, width: wd, height: h)
  // fullscreen: the window is as tall as a display it sits on
  let fs = displays.contains { abs($0.height - h) < 1 && $0.intersects(r) }
  let n = w["kCGWindowNumber"]!
  if h > 100 { c.append(((w["kCGWindowIsOnscreen"] as? Bool) ?? false, h * wd, "\(n) \(wd) \(h) \(fs ? 1 : 0)")) } } }
for x in c.sorted(by: { ($0.0 ? 1 : 0, $0.1) > ($1.0 ? 1 : 0, $1.1) }) { print(x.2) }' 2>/dev/null | head -1)
read -r ID WPT _ FS <<< "$INFO"
[ -n "$ID" ] || { echo "no bbgpu-host window${PID:+ for pid $PID} (is the game running?)" >&2; exit 1; }
if [[ $GAME != 1 ]]; then
  screencapture -x -l "$ID" "$OUT" && echo "$OUT"
  exit
fi
fail() { echo "$1" >&2; rm -f "$OUT"; exit 1; }
DIR=$(cd "$(dirname "$0")" && pwd)
screencapture -x -o -l "$ID" "$OUT" || fail "screencapture failed"
PXW=$(sips -g pixelWidth "$OUT" 2>/dev/null | awk '/pixelWidth/{print $2}')
PXH=$(sips -g pixelHeight "$OUT" 2>/dev/null | awk '/pixelHeight/{print $2}')
[[ -n $PXW && -n $PXH ]] || fail "cannot read pixel size of $OUT"
read -r X Y RW RH <<< "$(python3 "$DIR/bbapi/gamescreen.py" rect "$PXW" "$PXH" "$WPT" "$FS")" || fail "rect failed"
[[ -n $RH ]] || fail "rect failed"
# --cropOffset is always passed (0 0 = top-left; without it sips centres the crop)
sips -c "$RH" "$RW" --cropOffset "$Y" "$X" "$OUT" >/dev/null || fail "crop failed"
sips -z 1080 1920 "$OUT" >/dev/null || fail "resize failed"
FW=$(sips -g pixelWidth "$OUT" 2>/dev/null | awk '/pixelWidth/{print $2}')
FH=$(sips -g pixelHeight "$OUT" 2>/dev/null | awk '/pixelHeight/{print $2}')
[[ $FW == 1920 && $FH == 1080 ]] || fail "result is ${FW}x${FH}, not 1920x1080"
echo "$OUT"
