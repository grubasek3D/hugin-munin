#!/usr/bin/env bash
# Start the graph store, Neo4j Community (package 1.3a), only behind the hugin_poc cut: the
# container joins the Supabase stack's network, whose bridge the firewall unit
# hugin-poc-firewall cuts off (deploy/devbox/), so no firewall change was needed.
#
#   scripts/neo4j-up.sh
#
# Before the start: the unit must be active; the network is made or checked
# (scripts/lib/hugin-poc-network.sh, shared with supabase-up.sh); the image must be local and
# the pinned one (loaded from the offline set if missing, never pulled); no plugin or
# extension script may be asked for; NEO4J_PASSWORD is made in app/backend/.env at the first
# start and written to the container's auth file at every start, both through the app's
# secret source (python -m hugin.graph.admin; a .env others can read is refused). A stopped
# container of the same name is removed: every start runs with the current settings, and
# the data lives on bind mounts in var/neo4j/.
#
# After the start (a failure stops the container and exits 1): on the network and no other,
# the DNS server off the host, Bolt on 127.0.0.1:54630 only, restart=no (the store never
# comes back by itself at boot, before the firewall unit and without these checks), no
# plugin variable and no password in its environment, then a login over Bolt and the
# server's own settings, version and edition. Last, `docker stats` for the log.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
backend="$repo/app/backend"
python="$backend/.venv/bin/python"

# shellcheck source=lib/hugin-poc-network.sh
. "$here/lib/hugin-poc-network.sh"
# shellcheck source=lib/neo4j.sh
. "$here/lib/neo4j.sh"

# How long the login check waits for the store to come up, in seconds.
WAIT="${NEO4J_UP_WAIT:-120}"
# The entrypoint downloads plugins (wget) or sources a script when one of these is set.
REFUSED=(NEO4J_PLUGINS NEO4JLABS_PLUGINS EXTENSION_SCRIPT)
AUTH_IN_CONTAINER=/run/secrets/neo4j_auth

fail() { echo "${0##*/}: $*" >&2; exit 1; }
# The helper reads app/backend/.env through EnvSecrets; the caller's NEO4J_ variables are
# dropped, so the file is the one source of the password.
admin() {
  (cd "$backend" && env -u NEO4J_PASSWORD -u NEO4J_URI \
    "$python" -m hugin.graph.admin "$@" --env-file "$backend/.env")
}
stop_and_fail() {
  docker stop --timeout 60 "$NEO4J_CONTAINER" >/dev/null || true
  fail "$* (stopped; docker logs $NEO4J_CONTAINER)"
}

for name in "${REFUSED[@]}"; do
  [[ -z "${!name+set}" ]] || fail "$name is set in the environment: refused"
  ! grep -qE "^[[:space:]]*(export[[:space:]]+)?$name=" "$NEO4J_SETTINGS" \
    || fail "$name is set in $NEO4J_SETTINGS: refused"
done
bad="$(grep -vE '^[[:space:]]*(#|$)' "$NEO4J_SETTINGS" | grep -vE '^NEO4J_[A-Za-z0-9_]+=' || true)"
[[ -z "$bad" ]] || fail "$NEO4J_SETTINGS: not a NEO4J_ setting: ${bad%%$'\n'*}"
if grep -qE '^NEO4J_AUTH' "$NEO4J_SETTINGS"; then
  fail "$NEO4J_SETTINGS sets NEO4J_AUTH: the password reaches the container as a file"
fi

systemctl is-active --quiet "$HUGIN_POC_UNIT" \
  || fail "$HUGIN_POC_UNIT is not active: the store starts only behind its network cut" \
    "(deploy/devbox/install-hugin-poc-firewall.sh)"

hugin_poc_network || exit 1

# The image: the pinned one by id, local. Missing: loaded from the offline set after its
# SHA-256 is checked. Never pulled.
if ! docker image inspect "$NEO4J_IMAGE_ID" >/dev/null 2>&1; then
  [[ -f "$NEO4J_IMAGE_TAR" ]] \
    || fail "image $NEO4J_IMAGE_TAG ($NEO4J_IMAGE_ID) is not local and" \
      "$NEO4J_IMAGE_TAR is missing: run scripts/save-neo4j-image.sh where there is network"
  (cd "$(dirname "$NEO4J_IMAGE_TAR")" && sha256sum --check --quiet "${NEO4J_IMAGE_TAR}.sha256") \
    || fail "$NEO4J_IMAGE_TAR does not match ${NEO4J_IMAGE_TAR}.sha256"
  docker load --input "$NEO4J_IMAGE_TAR" >/dev/null
  docker image inspect "$NEO4J_IMAGE_ID" >/dev/null 2>&1 \
    || fail "$NEO4J_IMAGE_TAR did not hold image $NEO4J_IMAGE_ID"
  echo "${0##*/}: loaded $NEO4J_IMAGE_TAG from $NEO4J_IMAGE_TAR"
fi

# The container: this name only, and only if it is ours.
if docker container inspect "$NEO4J_CONTAINER" >/dev/null 2>&1; then
  IFS='|' read -r running label < <(docker container inspect --format \
    "{{.State.Running}}|{{index .Config.Labels \"${NEO4J_LABEL%%=*}\"}}" "$NEO4J_CONTAINER")
  [[ "$label" == "${NEO4J_LABEL#*=}" ]] \
    || fail "a container named $NEO4J_CONTAINER exists without the label $NEO4J_LABEL:" \
      "not ours, left alone"
  [[ "$running" == false ]] \
    || fail "$NEO4J_CONTAINER is running: scripts/neo4j-down.sh first"
  docker rm "$NEO4J_CONTAINER" >/dev/null
fi
if ss -ltnH "sport = :$NEO4J_PORT" | grep -q .; then
  fail "port $NEO4J_PORT is in use: $(ss -ltnH "sport = :$NEO4J_PORT" | awk '{print $4}')"
fi

# The password: made at the first start, then written where the container reads it.
# shellcheck source=lib/private-var.sh
source "$here/lib/private-var.sh"
private_var "$repo" || exit 1
mkdir -p "$NEO4J_STATE/data" "$NEO4J_STATE/logs"
chmod 0700 "$NEO4J_STATE" "$NEO4J_STATE/data" "$NEO4J_STATE/logs"
admin auth-file --out "$NEO4J_STATE/secrets/auth"

# The image's own configuration files, for the read-only container: its entrypoint copies
# /conf into the conf directory (a tmpfs) before it appends the settings, so the defaults
# (the JVM's flags among them) stay as built. Copied out of the image once per image id,
# from a container that is created and never started, with no network.
conf="$NEO4J_STATE/conf"
if [[ "$(cat "$NEO4J_STATE/conf.image" 2>/dev/null || true)" != "$NEO4J_IMAGE_ID" ]]; then
  rm -rf "$conf" "$NEO4J_STATE/conf.image"
  mkdir -p "$conf"
  # -v on rm: the image declares /data and /logs as volumes, so even a container that never
  # starts gets two anonymous ones.
  docker rm -v "${NEO4J_CONTAINER}_conf" >/dev/null 2>&1 || true
  docker create --name "${NEO4J_CONTAINER}_conf" --label "$NEO4J_LABEL" --network none \
    --pull never "$NEO4J_IMAGE_ID" >/dev/null
  docker cp --quiet "${NEO4J_CONTAINER}_conf:/var/lib/neo4j/conf/." "$conf/" \
    || { docker rm -v "${NEO4J_CONTAINER}_conf" >/dev/null; fail "could not copy the image's conf"; }
  docker rm -v "${NEO4J_CONTAINER}_conf" >/dev/null
  echo "$NEO4J_IMAGE_ID" >"$NEO4J_STATE/conf.image"
fi
chmod 0700 "$conf"
find "$conf" -type f -exec chmod 0600 {} +

# --user: the host user, so the files in var/neo4j are ours and the entrypoint skips its
#   root branch (chown, su-exec). --read-only: the image's files stay as built; the
#   entrypoint writes neo4j.conf into a tmpfs (from /conf), Java its scratch files into
#   /tmp. /tmp needs exec: JNA unpacks its native library there and maps it (Docker's tmpfs
#   is noexec by default; the first start failed on it, package 1.3a log).
# NEO4J_AUTH_PATH, not NEO4J_AUTH_FILE: the entrypoint reads the file for the first start's
#   set-initial-password and exports nothing, so the password is in no process environment
#   (with _FILE it exports NEO4J_AUTH, which the JVM inherits).
# --mount, not -v: the image declares /data and /logs as volumes; a bind mount on each keeps
#   Docker from making anonymous volumes.
# --add-host: Neo4j looks up the name of its listen address, 0.0.0.0, at the start; with no
#   answer from /etc/hosts the lookup went to the DNS server and was rejected by the cut,
#   twice, 4 s each (first start, package 1.3a log). Answered here, it never leaves.
docker run --detach --name "$NEO4J_CONTAINER" --label "$NEO4J_LABEL" \
  --pull never --restart no \
  --network "$HUGIN_POC_NETWORK" --dns "$HUGIN_POC_DNS" \
  --add-host "unspecified.invalid:0.0.0.0" \
  --publish "127.0.0.1:$NEO4J_PORT:$NEO4J_BOLT" \
  --memory 1280m --memory-swap 1280m --pids-limit 512 --cpus 2 \
  --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
  --read-only \
  --tmpfs "/tmp:rw,exec,nosuid,nodev,size=64m,mode=1777" \
  --tmpfs "/var/lib/neo4j/conf:rw,noexec,nosuid,nodev,size=1m,uid=$(id -u),gid=$(id -g),mode=0700" \
  --mount "type=bind,src=$conf,dst=/conf,readonly" \
  --mount "type=bind,src=$NEO4J_STATE/data,dst=/data" \
  --mount "type=bind,src=$NEO4J_STATE/logs,dst=/logs" \
  --mount "type=bind,src=$NEO4J_STATE/secrets/auth,dst=$AUTH_IN_CONTAINER,readonly" \
  --env "NEO4J_AUTH_PATH=$AUTH_IN_CONTAINER" \
  --env-file "$NEO4J_SETTINGS" \
  --stop-timeout 60 \
  "$NEO4J_IMAGE_ID" >/dev/null
# Until the checks below pass, any exit (Ctrl-C, kill, a failed command) stops the store:
# a store that was never checked is not left running (review of 1.3a).
checked=no
trap '[[ $checked == yes ]] || docker stop --timeout 60 "$NEO4J_CONTAINER" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

IFS='|' read -r mode networks dns ports restart < <(docker inspect --format \
  '{{.HostConfig.NetworkMode}}|{{range $k, $v := .NetworkSettings.Networks}}{{$k}},{{end}}|{{range .HostConfig.Dns}}{{.}},{{end}}|{{range $p, $b := .NetworkSettings.Ports}}{{range $b}}{{.HostIp}}:{{.HostPort}}->{{$p}},{{end}}{{end}}|{{.HostConfig.RestartPolicy.Name}}' \
  "$NEO4J_CONTAINER")
why=()
[[ "$mode" == "$HUGIN_POC_NETWORK" && "$networks" == "$HUGIN_POC_NETWORK," ]] \
  || why+=("network mode $mode, networks ${networks%,}")
[[ "$dns" == "$HUGIN_POC_DNS," ]] || why+=("DNS '${dns%,}', not $HUGIN_POC_DNS")
[[ "$ports" == "127.0.0.1:$NEO4J_PORT->$NEO4J_BOLT/tcp," ]] || why+=("ports ${ports%,}")
[[ "$restart" == no ]] || why+=("restart policy '$restart'")
env_names="$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' \
  "$NEO4J_CONTAINER" | cut -d= -f1)"
for name in "${REFUSED[@]}" NEO4J_AUTH NEO4J_PASSWORD; do
  ! grep -qx "$name" <<<"$env_names" || why+=("$name in its environment")
done
((${#why[@]} == 0)) || stop_and_fail "$NEO4J_CONTAINER not as the cut needs it: $(
  IFS=';'
  echo "${why[*]}"
)"

admin check --uri "bolt://127.0.0.1:$NEO4J_PORT" --version "$NEO4J_VERSION" --wait "$WAIT" \
  || stop_and_fail "the store is not reachable or not as configured"
checked=yes

docker stats --no-stream --format '{{.Name}} mem {{.MemUsage}} ({{.MemPerc}}) cpu {{.CPUPerc}} pids {{.PIDs}}' \
  "$NEO4J_CONTAINER"
echo "${0##*/}: $NEO4J_CONTAINER on $HUGIN_POC_NETWORK only, DNS $HUGIN_POC_DNS, Bolt on" \
  "127.0.0.1:$NEO4J_PORT, no restart at boot"
