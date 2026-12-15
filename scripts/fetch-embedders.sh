#!/usr/bin/env bash
# Fetch the embedder GGUF files of package 1.6 into vendor/models/embed/ and pin them by
# SHA-256 (design: design note tech/retrieval-v1.md, section 3.1 and build step 1). The only
# network use of the retrieval work, run by hand on a machine that has a network; the app
# and the model router never download anything. A file is moved into place only after its
# size and SHA-256 match; on a difference the script stops and keeps nothing.
#
#   scripts/fetch-embedders.sh FILE
#
# FILE is the model file's name, the field `file` of the embedder's entry in
# config/embedders.toml. The script keeps the download's own pins, by file: the repository,
# the commit, the size and the SHA-256. The registry names the embedder and its file;
# tests/test_embeddings.py checks that the revision and SHA-256 of the embedder in use equal
# the pins here. A new embedder file needs a new pin below.
#
# Deferred by the user (2026-10-27): arctic-embed-l-v2.0 and multilingual-e5-large, which
# exist only as community conversions. They get an entry here when that is decided.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dest="$here/../vendor/models/embed"

# file | repository | commit | bytes | sha256
case "${1:-}" in
  Qwen3-Embedding-0.6B-Q8_0.gguf)
    repo="Qwen/Qwen3-Embedding-0.6B-GGUF"
    commit="370f27d7550e0def9b39c1f16d3fbaa13aa67728"  # pragma: allowlist secret (a Hugging Face commit id)
    file="Qwen3-Embedding-0.6B-Q8_0.gguf"
    bytes=639150592
    sha="06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"  # pragma: allowlist secret (the file's SHA-256 pin)
    ;;
  *) echo "usage: ${0##*/} FILE (pinned: Qwen3-Embedding-0.6B-Q8_0.gguf)" >&2; exit 64 ;;
esac

mkdir -p "$dest"
if [[ -f "$dest/$file" ]] && [[ "$(sha256sum "$dest/$file" | cut -d' ' -f1)" == "$sha" ]]; then
  echo "$file: already present, SHA-256 matches"
  ( cd "$dest" && sha256sum "$file" >"$file.sha256" )
  exit 0
fi
part="$(mktemp -d "$dest/.fetch.XXXXXX")"
trap 'rm -rf "$part"' EXIT
curl -fL --retry 3 --proto '=https' -o "$part/$file" \
  "https://huggingface.co/$repo/resolve/$commit/$file"
got_bytes="$(stat -c %s "$part/$file")"
got_sha="$(sha256sum "$part/$file" | cut -d' ' -f1)"
echo "size   $got_bytes (expected $bytes)"
echo "sha256 $got_sha"
echo "       $sha (expected)"
[[ "$got_bytes" == "$bytes" && "$got_sha" == "$sha" ]] || { echo "MISMATCH, nothing kept" >&2; exit 1; }
chmod 444 "$part/$file"
mv "$part/$file" "$dest/$file"
( cd "$dest" && sha256sum "$file" >"$file.sha256" )
echo "$file: pinned and in place"
