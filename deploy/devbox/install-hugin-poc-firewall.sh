#!/usr/bin/env bash
# Install the network cut of the hugin_poc stack on devbox (package 0.7): the rule script
# and its unit, enabled and started, then restarted once to show that the rules do not
# pile up. The back-out is --uninstall: unit off, rules and files removed.
#
#   sudo bash deploy/devbox/install-hugin-poc-firewall.sh
#   sudo bash deploy/devbox/install-hugin-poc-firewall.sh --uninstall
#
# Docker is not restarted and no container is touched. Shares no file with F-029's guard.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
script=/usr/local/sbin/hugin-poc-firewall
unit=/etc/systemd/system/hugin-poc-firewall.service

fail() { echo "${0##*/}: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }

[[ "$(id -u)" == 0 ]] || fail "run it with sudo"

if [[ "${1:-}" == --uninstall ]]; then
  systemctl disable --now hugin-poc-firewall.service 2>/dev/null || true
  [[ -x "$script" ]] && "$script" remove
  rm -f "$script" "$unit"
  systemctl daemon-reload
  echo "${0##*/}: uninstalled; the hugin_poc bridge is no longer cut off"
  exit 0
fi
[[ -z "${1:-}" ]] || fail "usage: ${0##*/} [--uninstall]"

step "install"
install -m 0755 "$here/hugin-poc-firewall" "$script"
install -m 0644 "$here/hugin-poc-firewall.service" "$unit"
systemctl daemon-reload
systemctl enable --now hugin-poc-firewall.service

step "restart once: the rules must not pile up"
systemctl restart hugin-poc-firewall.service
systemctl is-active hugin-poc-firewall.service

step "status"
"$script" status
