# shellcheck shell=bash
# var/ is the owner's alone (user decision 11 of 2026-12-12, threat model question 13): the
# call log, the stores' state and every run's evidence live under it. Made 0700 when missing,
# refused when group or others may use it, or when it is not a directory. A plain
# `mkdir -p var/x` would make var/ with the umask's mode (0775 on devbox). The app does the
# same (hugin/core/private_dirs.py), and deploy/devbox/hugin-jail on its own.
#
#   source "$repo/scripts/lib/private-var.sh"
#   private_var "$repo" || exit 1
private_var() {
  local var="$1/var" mode me="${0##*/}"
  [[ -e "$var" || -L "$var" ]] || mkdir -m 0700 "$var" || return 1
  if [[ -L "$var" || ! -d "$var" ]]; then
    echo "$me: $var is not a directory" >&2
    return 1
  fi
  mode="$(stat -c %a "$var")"
  if ((8#$mode & 8#077)); then
    echo "$me: $var is open to other users (mode $mode): chmod 700 $var" >&2
    return 1
  fi
}
