#!/bin/bash
# One-time setup. Safe to run again.
#   ./setup.sh [--dry-run] [--skip-port] [--skip-models] [--skip-helpers]
# Env: BB_GAME_DIR = your decrypted Bloodborne 1.09 folder (default ~/Bloodborne/CUSA03173).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PORT="$ROOT/bloodborne_mac_port"
GAME="${BB_GAME_DIR:-$HOME/Bloodborne/CUSA03173}"
BREW_FORMULAE="cmake ninja nasm glslang pkgconf boost cryptopp"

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

step "Checking requirements"
missing=0
need() { echo "missing: $1"; echo "  fix: $2"; missing=1; }
[ "$(uname -m)" = arm64 ] || need "Apple Silicon Mac" "this project does not run on Intel Macs"
{ xcode-select -p >/dev/null 2>&1 && command -v swiftc >/dev/null; } || need "Xcode command line tools" "xcode-select --install"
[ -f "$GAME/eboot.bin" ] || need "game files in $GAME" "set BB_GAME_DIR to your own decrypted Bloodborne 1.09 folder"
PY=""
for p in python3.13 python3.12 python3.11 python3; do
  if command -v $p >/dev/null && $p -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then PY=$p; break; fi
done
[ -n "$PY" ] || need "Python 3.11 or newer" "brew install python@3.13"
if [ "$DO_PORT" = 1 ]; then
  arch -x86_64 /usr/bin/true >/dev/null 2>&1 || need "Rosetta 2" "softwareupdate --install-rosetta"
  if command -v brew >/dev/null; then
    for f in $BREW_FORMULAE; do brew list --formula "$f" >/dev/null 2>&1 || need "$f" "brew install $f"; done
  else
    need "Homebrew" "https://brew.sh"
  fi
fi
if [ "$missing" = 1 ]; then
  [ "$DRY" = 1 ] || { echo; echo "Fix the above, then run ./setup.sh again."; exit 2; }
else
  echo "all found"
fi

step "Port source (submodule)"
run git submodule update --init --recursive

step "Python packages"
[ -x .venv/bin/python ] || run "${PY:-python3}" -m venv .venv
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
echo "Next: README.md, 'Run'. Grant your terminal Screen Recording in System Settings > Privacy & Security."
