#!/usr/bin/env bash
# Install Node.js for the explorer's frontend under /opt (user decisions D93 and D94,
# 2026-11-13): the Node 26 LTS release pinned below, from the official linux-x64 tarball,
# checked before anything is written under /opt. The distribution's Node 18
# (/usr/bin/node) stays as it is, and nothing is put on PATH: scripts/fe puts
# /opt/node/bin first for the frontend's commands. /opt is outside $HOME, which the
# network jail hides.
#
#   scripts/install-node.sh              # download into a temporary directory, check, install
#   scripts/install-node.sh --from DIR   # the same with the four files already in DIR
#
# Run it as yourself, not through sudo: it downloads and checks as you, and calls sudo
# once, for the writes under /opt, after every check has passed. With --from, DIR holds
# node-v<version>-linux-x64.tar.xz, SHASUMS256.txt, SHASUMS256.txt.sig and pubring.kbx
# (the keyring file named below); they are copied and checked like a download.
#
# The checks, in order. Any failure stops the script before /opt is touched.
#   1. pubring.kbx is the release keyring pinned below (its git blob id).
#   2. gpgv, with that keyring only, finds good signatures on SHASUMS256.txt.
#   3. Each signature's primary key is one of the releasers' keys pinned below. gpgv
#      trusts every key in its keyring and checks neither expiry nor revocation.
#   4. The tarball's line in the signed SHASUMS256.txt carries the SHA-256 pinned below,
#      and sha256sum --check on that one line passes.
# The tarball is then unpacked as you, and its node must answer the pinned version. The
# one sudo call copies the tree to /opt/node-v<version>-linux-x64, owned by root and
# writable by root only, writes the SHA-256 of its files next to it
# (/opt/node-v<version>-linux-x64.sha256), and points the symlink /opt/node at it. An
# older version stays where it is; the script prints how to remove it.
#
# Run again, it downloads nothing when the pinned version is in place and verifies: owned
# by root, writable by root only, its files as listed in the .sha256 file, its node the
# pinned version. If /opt/node points elsewhere, it is pointed at that version.
set -euo pipefail

# Node 26.13.1 "Lithium", LTS, released 2026-11-10 (nodejs.org/dist/index.json, read
# 2026-11-13). The tarball's SHA-256 as dist/v26.13.1/SHASUMS256.txt lists it.
NODE_VERSION=26.13.1
NODE_SHA256=5c063e46bab0fbc1c17cc445d7ff129cbdcd0471be6ed83b6ab864f8143bc864
# The keyring of the active release keys: gpg-only-active-keys/pubring.kbx of
# github.com/nodejs/release-keys at the newest commit of main on 2026-11-13 (2026-09-01,
# "keyring: update expiry for RafaelGSS key"). The git blob id is the file's content
# hash as the repository lists it at that commit; git hash-object recomputes it.
KEYRING_COMMIT=481637f813e912c4aa3622d7964ab426c97b8e8d
KEYRING_BLOB=bae91a9ce595d5775a2e2a998af04dee044c865d
KEYRING_URL="https://raw.githubusercontent.com/nodejs/release-keys/$KEYRING_COMMIT/gpg-only-active-keys/pubring.kbx"
# The releasers' primary keys, from "Release keys" in the README of github.com/nodejs/node
# (read 2026-11-13). All eight are in keys.list at KEYRING_COMMIT.
RELEASERS=(
  5BE8A3F6C8A5C01D106C0AD820B1A390B168D356  # Antoine du Hamel
  DD792F5973C6DE52C432CBDAC77ABFA00DDBF2B7  # Juan José Arboleda
  CC68F5A3106FF448322E48ED27F5E38D5B0A215F  # Marco Ippolito
  890C08DB8579162FEE0DF9DB8BEAB4DFCF555EF4  # Rafael Gonzaga
  C82FA3AE1CBEDC6BE46B9360C43CEC45C17AB93C  # Richard Lau
  108F52B48DB57BB0CC439B2997B01419BD92F80A  # Ruy Adorno
  655F3B5C1FB3FA8D1A0CA6BDE4A7D232B936D2FD  # Stewart X Addison
  A363A499291CBBC940DD62E41F10027AF002F8B0  # Ulises Gascón
)

# Where it goes and who owns it.
OPT=/opt
OWNER=root

fail() { echo "${0##*/}: $*" >&2; exit 1; }
usage() { echo "usage: ${0##*/} [--from DIR]" >&2; exit 64; }
as_root() { sudo -- "$@"; }

from=
case "$#:${1:-}" in
  0:) ;;
  2:--from) from="$2" ;;
  *) usage ;;
esac

((EUID != 0)) || fail "run it as yourself, not as root: it calls sudo for the writes under $OPT"
[[ "$(uname -sm)" == "Linux x86_64" ]] || fail "this is the linux-x64 build; this machine is $(uname -sm)"
tools=(gpgv git sha256sum tar xz)
[[ -n "$from" ]] || tools+=(curl)
for tool in "${tools[@]}"; do
  type -P "$tool" >/dev/null || fail "$tool not found"
done

name="node-v$NODE_VERSION-linux-x64"
tarball="$name.tar.xz"
target="$OPT/$name"
manifest="$target.sha256"
link="$OPT/node"

[[ ! -e "$link" || -L "$link" ]] || fail "$link exists and is not a symlink: move it away first"

# The pinned version in place: owned by $OWNER, writable by nobody else, its files as the
# manifest lists them, its node the pinned version.
installed_ok() {
  [[ -d "$target" && ! -L "$target" && -f "$manifest" ]] || return 1
  [[ -z "$(find "$target" "$manifest" \( ! -user "$OWNER" -o \( ! -type l -perm /022 \) \) \
    -print -quit)" ]] || return 1
  (cd "$target" && sha256sum --quiet --strict --check "$manifest") >/dev/null 2>&1 || return 1
  [[ "$("$target/bin/node" --version)" == "v$NODE_VERSION" ]]
}

# Print the other versions under $OPT, each with the commands that remove it.
report_others() {
  local dir
  for dir in "$OPT"/node-v*-linux-x64; do
    [[ -d "$dir" && "$dir" != "$target" ]] || continue
    echo "${0##*/}: ${dir##*/} is still in $OPT; to remove it:"
    echo "  sudo rm -rf $dir"
    [[ ! -e "$dir.sha256" ]] || echo "  sudo rm -f $dir.sha256"
  done
}

# Run as root, after $opt and $name are set: $opt/node points at $name, replaced in one
# rename.
# shellcheck disable=SC2016
point_link='
  ln -sfn -- "$name" "$opt/.node.new"
  mv -Tf -- "$opt/.node.new" "$opt/node"
'

if installed_ok; then
  if [[ "$(readlink "$link" || true)" != "$name" ]]; then
    echo "${0##*/}: $target is installed and verifies; pointing $link at it (sudo)"
    # shellcheck disable=SC2016
    as_root bash -c 'set -euo pipefail; opt=$1 name=$2'"$point_link" point-link "$OPT" "$name"
  else
    echo "${0##*/}: $target is installed and verifies; $link points at it"
  fi
  report_others
  "$link/bin/node" --version
  exit 0
fi
[[ ! -e "$target" && ! -e "$manifest" ]] \
  || fail "$target exists but does not verify (owner, permissions, files or version);" \
    "remove it, then run this again:"$'\n'"  sudo rm -rf $target"$'\n'"  sudo rm -f $manifest"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

files=("$tarball" SHASUMS256.txt SHASUMS256.txt.sig pubring.kbx)
if [[ -n "$from" ]]; then
  for file in "${files[@]}"; do
    [[ -f "$from/$file" ]] || fail "$from/$file not found; --from needs ${files[*]}"
    cp -- "$from/$file" "$tmp/$file"
  done
else
  dist="https://nodejs.org/dist/v$NODE_VERSION"
  for url in "$dist/$tarball" "$dist/SHASUMS256.txt" "$dist/SHASUMS256.txt.sig" "$KEYRING_URL"; do
    echo "${0##*/}: downloading $url"
    curl -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 --retry 3 \
      -o "$tmp/${url##*/}" "$url"
  done
fi

# 1. The keyring.
blob="$(git hash-object --no-filters -- "$tmp/pubring.kbx")"
[[ "$blob" == "$KEYRING_BLOB" ]] \
  || fail "pubring.kbx is not the pinned keyring (git blob $blob, pinned $KEYRING_BLOB)"

# 2. The signature, with that keyring alone: an empty home directory, so nothing from
# ~/.gnupg takes part.
mkdir -m 700 "$tmp/gnupg"
gpgv --homedir "$tmp/gnupg" --keyring "$tmp/pubring.kbx" --status-fd 3 \
  "$tmp/SHASUMS256.txt.sig" "$tmp/SHASUMS256.txt" 3>"$tmp/gpgv.status" \
  || fail "SHASUMS256.txt: the signature does not verify with the pinned keyring"

# 3. Who signed: the last field of a VALIDSIG status line is the primary key's fingerprint.
signers="$(awk '$1 == "[GNUPG:]" && $2 == "VALIDSIG" { print $NF }' "$tmp/gpgv.status")"
[[ -n "$signers" ]] || fail "SHASUMS256.txt: gpgv reported no valid signature"
for fpr in $signers; do
  [[ " ${RELEASERS[*]} " == *" $fpr "* ]] \
    || fail "SHASUMS256.txt is signed by $fpr, which is not one of the pinned releasers' keys"
  echo "${0##*/}: SHASUMS256.txt has a good signature by releaser key $fpr"
done

# 4. The tarball, on its own line of the signed list.
line="$(awk -v file="$tarball" '$2 == file' "$tmp/SHASUMS256.txt")"
[[ -n "$line" && "$line" != *$'\n'* ]] || fail "SHASUMS256.txt has no single line for $tarball"
[[ "${line%% *}" == "$NODE_SHA256" ]] \
  || fail "SHASUMS256.txt lists ${line%% *} for $tarball, not the pinned $NODE_SHA256"
(cd "$tmp" && sha256sum --check --strict <<<"$line") \
  || fail "$tarball does not match its SHA-256"

# Unpacked as you; its node must run here (the C library) and answer the pinned version.
mkdir "$tmp/unpacked"
tar -xJf "$tmp/$tarball" -C "$tmp/unpacked" --no-same-owner
[[ "$(ls -A "$tmp/unpacked")" == "$name" && -x "$tmp/unpacked/$name/bin/node" ]] \
  || fail "$tarball does not hold $name/bin/node alone"
version="$("$tmp/unpacked/$name/bin/node" --version)" || fail "the unpacked node does not run"
[[ "$version" == "v$NODE_VERSION" ]] || fail "the unpacked node is $version, not v$NODE_VERSION"
(cd "$tmp/unpacked/$name" && find . -type f -exec sha256sum -- {} +) >"$tmp/$name.sha256"

# Everything that runs as root, in one sudo call, with its inputs as arguments: the
# unpacked tree, its manifest, $OPT, the directory name, the owner. The tree is made whole
# under a hidden name and renamed into place.
# shellcheck disable=SC2016
install_tree='
  set -euo pipefail
  umask 022
  src=$1 list=$2 opt=$3 name=$4 owner=$5
  staging="$opt/.$name.new"
  rm -rf -- "$staging"
  cp -a -- "$src" "$staging"
  chown -hR -- "$owner:" "$staging"
  chmod -R go-w -- "$staging"
  mv -T -- "$staging" "$opt/$name"
  cp -- "$list" "$opt/$name.sha256"
  chown -- "$owner:" "$opt/$name.sha256"
  chmod 644 -- "$opt/$name.sha256"
'
echo "${0##*/}: checks passed; installing into $target and pointing $link at it (sudo)"
as_root bash -c "$install_tree$point_link" install-node \
  "$tmp/unpacked/$name" "$tmp/$name.sha256" "$OPT" "$name" "$OWNER"
installed_ok || fail "$target does not verify after the install"
report_others
"$link/bin/node" --version
