#!/bin/bash
# One-time setup. Safe to run again. Anything missing is installed after you say yes.
#   ./setup.sh [--dry-run] [--skip-port] [--skip-models] [--skip-helpers]
# Env: BB_GAME_DIR = your decrypted Bloodborne 1.09 folder (else you are asked, default ~/Bloodborne/CUSA03173).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PORT="$ROOT/bloodborne_mac_port"
GAME="${BB_GAME_DIR:-$(cat .game_dir 2>/dev/null || echo "$HOME/Bloodborne/CUSA03173")}"
BREW_FORMULAE="cmake ninja nasm glslang pkgconf boost cryptopp"
export PYTHONDONTWRITEBYTECODE=1

DRY=0; DO_PORT=1; DO_MODELS=1; DO_HELPERS=1
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --skip-port) DO_PORT=0 ;;
    --skip-models) DO_MODELS=0 ;;
    --skip-helpers) DO_HELPERS=0 ;;
    -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
    *) echo "unknown option $a (see --help)" >&2; exit 1 ;;
  esac
done

step() { echo; echo "== $*"; }
run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
ask() { local a; printf '%s [y/N] ' "$1"; read -r a || a=n; [[ $a == [yY]* ]]; }
fail() { echo "$*" >&2; exit 2; }

missing=0
# ensure NAME CHECK INSTALL [SHOWN]: if CHECK fails, offer to run INSTALL (SHOWN = what the user sees)
ensure() {
  local name="$1" check="$2" install="$3" shown="${4:-$3}"
  if eval "$check" >/dev/null 2>&1; then echo "ok: $name"; return 0; fi
  echo "missing: $name"
  if [ "$DRY" = 1 ]; then echo "  would ask to run: $shown"; return 0; fi
  if ask "  Install now? ($shown)"; then
    eval "$install" || true
    if eval "$check" >/dev/null 2>&1; then echo "ok: $name"; return 0; fi
  fi
  echo "  still missing. Run: $shown"
  missing=1
}

install_clt() {
  xcode-select --install || true
  echo "Finish the installer window, then press Enter."
  read -r _ || true
}
load_brew() { if ! command -v brew >/dev/null && [ -x /opt/homebrew/bin/brew ]; then eval "$(/opt/homebrew/bin/brew shellenv)"; fi; }
find_python() {
  local p
  for p in python3.13 python3.12 python3.11 python3; do
    if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then echo "$p"; return 0; fi
  done
  return 1
}

step "Checking requirements"
[ "$(uname -m)" = arm64 ] || fail "This project needs an Apple Silicon Mac."
load_brew
ensure "Xcode command line tools" 'xcode-select -p && command -v swiftc' install_clt "xcode-select --install"
if [ "$DO_PORT" = 1 ]; then
  ensure "Rosetta 2" 'arch -x86_64 /usr/bin/true' 'softwareupdate --install-rosetta' "softwareupdate --install-rosetta"
fi
if [ "$DO_PORT" = 1 ] || ! find_python >/dev/null; then
  ensure "Homebrew" 'load_brew; command -v brew' \
    '/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"' \
    "the installer from https://brew.sh"
fi
if [ "$DO_PORT" = 1 ] && command -v brew >/dev/null; then
  need=""
  for f in $BREW_FORMULAE; do brew list --formula "$f" >/dev/null 2>&1 || need="$need $f"; done
  need="${need# }"
  if [ -n "$need" ]; then
    ensure "build tools ($need)" "brew list --formula $need" "brew install $need"
  else
    echo "ok: build tools"
  fi
fi
ensure "Python 3.11 or newer" find_python "brew install python@3.13"
[ "$missing" = 0 ] || fail "Fix the above, then run ./setup.sh again."
PY="$(find_python || echo python3)"

step "Port source (submodule)"
run git submodule update --init --recursive

step "Game folder"
if [ "$DRY" != 1 ] && [ ! -f "$GAME/eboot.bin" ]; then
  echo "No game found in $GAME"
  printf 'Path to your decrypted CUSA03173 folder (you can drag it here): '
  answer=""
  read answer || true   # no -r: a dragged path escapes spaces with backslashes
  answer="${answer/#\~/$HOME}"
  [ -z "$answer" ] || GAME="${answer%/}"
fi
if [ ! -f "$GAME/eboot.bin" ]; then
  [ "$DRY" = 1 ] || fail "No eboot.bin in $GAME. This needs your own decrypted Bloodborne with the 1.09 update."
  echo "missing: game files in $GAME"
elif [ -f "$PORT/scripts/game_check.py" ]; then
  result="$("$PY" "$PORT/scripts/game_check.py" "$GAME" 2>&1)" || fail "${result:-game check failed}"
  echo "ok: CUSA03173 1.09 in $GAME"
  [ "$DRY" = 1 ] || printf '%s\n' "$GAME" > .game_dir   # tools/launch_game.sh reads this
fi

step "Screen Recording permission (menu tools read the game window)"
can_capture() { swift -e 'import CoreGraphics; import Foundation; exit(CGPreflightScreenCaptureAccess() ? 0 : 1)' >/dev/null 2>&1; }
CAPTURE_NOTE=""
if can_capture; then
  echo "ok: allowed for this terminal"
elif [ "$DRY" = 1 ]; then
  echo "missing: would ask macOS for it and open System Settings"
else
  echo "Asking macOS for it: turn on your terminal app in the window that opens."
  swift -e 'import CoreGraphics; _ = CGRequestScreenCaptureAccess()' || true
  open "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture" || true
  printf 'Press Enter when done.'
  read -r _ || true
  CAPTURE_NOTE="Quit and reopen your terminal so Screen Recording takes effect."
fi

step "Python packages"
[ -x .venv/bin/python ] || run "$PY" -m venv .venv
run .venv/bin/python -m pip install -r requirements.txt

if [ "$DO_HELPERS" = 1 ]; then
  step "Memory helpers (asks for your password)"
  if [ "$DRY" = 1 ]; then tools/install_helpers.sh --dry-run; else tools/install_helpers.sh; fi
fi

step "Screen reader (bb_ocr)"
run mkdir -p tools/bin
run swiftc -O tools/ocr.swift -o tools/bin/bb_ocr

if [ "$DO_MODELS" = 1 ]; then
  step "Models (about 2.6 GB)"
  run .venv/bin/hf download Qwen/Qwen3-4B-MLX-4bit --revision 52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495 \
    --local-dir models/qwen3-4b/weights
  run .venv/bin/hf download Qwen/Qwen3-0.6B-MLX-4bit --revision 173234aa840d113125e9f2271100ddbaf16c9620 \
    --local-dir models/qwen3-0.6b/weights
  run .venv/bin/hf download mlx-community/whisper-base-mlx   # voice, goes to the Hugging Face cache
fi

if [ "$DO_PORT" = 1 ]; then
  step "Mac port build (the first one takes a long time)"
  run bash -c "cd '$PORT' && bash scripts/macos/bootstrap_deps.sh"
  run bash -c "cd '$PORT' && BB_DEPS_ARCH=arm64 bash scripts/macos/bootstrap_deps.sh"
  run bash -c "cd '$PORT' && OBJCXXFLAGS=-fexperimental-library CXXFLAGS=-fexperimental-library LDFLAGS=-fexperimental-library bash build_macos.sh"
fi

step "Done"
[ -z "$CAPTURE_NOTE" ] || echo "$CAPTURE_NOTE"
echo "Next: README.md, 'Run'."
