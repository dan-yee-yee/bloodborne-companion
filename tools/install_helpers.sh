#!/bin/bash
# Install the root-owned memory helpers and the sudo rule that lets YOU run them without a password:
#   bb_read, bb_scan   read the running game's memory
#   bb_write           narrow debug writer (teleport, enemy AI, quest flags)
# Each one refuses any process not named bb-probe. They are copied out of the project so that nothing
# running as you can edit what runs as root.
#
#   tools/install_helpers.sh [--dry-run] [--status] [--uninstall]
#   --dry-run    show what would happen and the sudo rule; change nothing
#   --status     check the installed helpers (no password)
#   --uninstall  remove the helpers and the sudo rule
# Env (tests only): BB_SBIN_DIR, BB_SUDOERS_DIR override paths; BB_FAKE_ROOT=1 skips root and owner checks.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
SBIN="${BB_SBIN_DIR:-/usr/local/sbin}"
SUDOERS_DIR="${BB_SUDOERS_DIR:-/etc/sudoers.d}"
RULE="$SUDOERS_DIR/bloodborne-companion"
FAKE="${BB_FAKE_ROOT:-0}"
HELPERS="bb_read bb_scan bb_write"

die() { echo "install_helpers: $*" >&2; exit 1; }

MODE=install; DRY=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --status) MODE=status ;;
    --uninstall) MODE=uninstall ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) die "unknown option $a (see --help)" ;;
  esac
done

# The user the rule is for: whoever called sudo, else the current user.
USER_NAME="${SUDO_USER:-$(id -un)}"
[[ "$USER_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || die "refusing user name '$USER_NAME'"
[ "$USER_NAME" != root ] || die "run this as your own user; it asks for sudo itself"

if [ "$MODE" = status ]; then
  st=0
  for h in $HELPERS; do
    if cmp -s "$HERE/$h.py" "$SBIN/$h" && sudo -n -l "$SBIN/$h" >/dev/null 2>&1; then echo "$h: ok"
    else echo "$h: missing, outdated or not in the sudo rule"; st=1; fi
  done
  exit $st
fi

if [ "$DRY" = 1 ]; then
  if [ "$MODE" = uninstall ]; then
    for h in $HELPERS; do echo "would remove $SBIN/$h"; done
    echo "would remove $RULE"
    exit 0
  fi
elif [ "$FAKE" != 1 ] && [ "$(id -u)" != 0 ]; then
  echo "Your admin password is needed once to $MODE the memory helpers."
  exec sudo /bin/bash "$HERE/$(basename "$0")" "$@"
fi

if [ "$MODE" = uninstall ]; then
  for h in $HELPERS; do rm -f "${SBIN:?}/${h:?}"; done
  rm -f "${RULE:?}"
  echo "helpers and sudo rule removed"
  exit 0
fi

# A folder that anyone but root can write to would let them replace a helper and become root.
safe_dir() {
  local d="$1" owner mode
  [ "$FAKE" = 1 ] && return 0
  while [ -n "$d" ] && [ "$d" != / ]; do
    if [ -e "$d" ]; then
      read -r owner mode <<< "$(stat -L -f '%u %Lp' "$d")"
      [ "$owner" = 0 ] || die "$d is not owned by root: fix with  sudo chown root:wheel $d"
      [ $(( 8#$mode & 8#022 )) = 0 ] || die "$d is writable by others: fix with  sudo chmod go-w $d"
    fi
    d="$(dirname "$d")"
  done
}
safe_dir "$SBIN"

for h in $HELPERS; do [ -f "$HERE/$h.py" ] || die "missing $HERE/$h.py"; done

TMP="$(mktemp "${TMPDIR:-/tmp}/bbc-sudoers.XXXXXX")"
trap 'rm -f "${TMP:?}"' EXIT
list=""
for h in $HELPERS; do list="${list:+$list, }$SBIN/$h"; done
{ echo "# Bloodborne companion memory helpers (tools/install_helpers.sh)"
  echo "$USER_NAME ALL=(root) NOPASSWD: $list"; } > "$TMP"
visudo -cf "$TMP" >/dev/null || die "generated sudo rule is invalid; nothing changed"

if [ "$DRY" = 1 ]; then
  for h in $HELPERS; do echo "would install $HERE/$h.py -> $SBIN/$h (root, 0755)"; done
  echo "would write $RULE (root, 0440):"; sed 's/^/  /' "$TMP"
  exit 0
fi

mkdir -p "$SBIN" "$SUDOERS_DIR"
put() {  # source target mode: copy next to the target, then move into place
  local t="$2.new.$$"
  cp "$1" "$t"
  [ "$FAKE" = 1 ] || chown root:wheel "$t"
  chmod "$3" "$t"
  mv -f "$t" "$2"
  echo "installed $2"
}
for h in $HELPERS; do put "$HERE/$h.py" "$SBIN/$h" 0755; done
put "$TMP" "$RULE" 0440   # the staged name has a dot, so sudo ignores it until it is moved
