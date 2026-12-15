#!/usr/bin/env bash
# Put the graph store's image into the offline set (package 1.3a): pull it by its index
# digest, check that it is the pinned image, and save it to vendor/images/ (gitignored),
# with its SHA-256 and digests next to it. With the wheels (scripts/build-offline-set.sh)
# this is the one step that needs the network; scripts/neo4j-up.sh loads the tar when the
# image is missing and never pulls.
#
#   scripts/save-neo4j-image.sh
#
# The daemon pulls, in the host's namespace, outside the hugin_poc cut; no container runs.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"

# shellcheck source=lib/neo4j.sh
. "$here/lib/neo4j.sh"

fail() { echo "${0##*/}: $*" >&2; exit 1; }

ref="neo4j@$NEO4J_IMAGE_DIGEST"
# By id first: an image loaded from a tar has no registry digest, only its id.
if docker image inspect "$NEO4J_IMAGE_ID" >/dev/null 2>&1; then
  id="$NEO4J_IMAGE_ID"
else
  docker pull --quiet "$ref" >/dev/null
  id="$(docker image inspect --format '{{.Id}}' "$ref")"
fi
[[ "$id" == "$NEO4J_IMAGE_ID" ]] \
  || fail "$ref is image $id, not $NEO4J_IMAGE_ID (scripts/lib/neo4j.sh)"
# A readable name for the loaded copy; the scripts run the image by id.
docker tag "$id" "$NEO4J_IMAGE_TAG"

dir="$(dirname "$NEO4J_IMAGE_TAR")"
tar="$(basename "$NEO4J_IMAGE_TAR")"
mkdir -p "$dir"
# Saved aside and moved into place at the end: a failed save leaves the previous copy.
staging="$NEO4J_IMAGE_TAR.new"
trap 'rm -f "$staging"' EXIT
docker save --output "$staging" "$NEO4J_IMAGE_TAG"
mv "$staging" "$NEO4J_IMAGE_TAR"
(cd "$dir" && sha256sum "$tar" >"$tar.sha256")
cat >"$NEO4J_IMAGE_TAR.digests" <<EOF
tag           $NEO4J_IMAGE_TAG
index digest  $NEO4J_IMAGE_DIGEST
linux/amd64   $NEO4J_IMAGE_AMD64
image id      $id
saved         $(date -u +%FT%TZ)
EOF
echo "${0##*/}: $NEO4J_IMAGE_TAR ($(du -h "$NEO4J_IMAGE_TAR" | cut -f1)), sha256" \
  "$(cut -d' ' -f1 "$NEO4J_IMAGE_TAR.sha256")"
