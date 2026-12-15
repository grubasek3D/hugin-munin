#!/usr/bin/env bash
# The offline-start test of the graph store at its boundary (package 1.3a), in the shape of
# check-supabase-offline.sh: the store is stopped (hugin_poc_neo4j only) and started again
# through scripts/neo4j-up.sh, with two recorders, then the cut is probed on the fresh
# container. Green means the store started with no path out.
#
#   scripts/check-neo4j-offline.sh
#   NEO4J_CHECK_QUIET=600 scripts/check-neo4j-offline.sh    # a longer quiet window
#
# (a) `docker events` for the whole start: any image pull is red, and so is a container
#     named hugin_poc_neo4j that joins any network but supabase_network_hugin_poc, or none.
# (c) the kernel log of the HUGIN-POC chain from the start through a quiet window after it
#     (NEO4J_CHECK_QUIET seconds, default 60): every line from the store's address is the
#     store trying to reach out (blocked); each is red until it is named and switched off.
# Then the container as started (read-only, the host user, no capabilities, no plugin
# variable, no password in its environment, restart=no), the server's own settings, and the
# probes: from inside the container, TCP and DNS out, the names of Neo4j's report
# endpoints, the host's ports on the bridge's gateway, the HTTP port; from the server
# itself, LOAD CSV from an address and from a name outside (the one outbound path a query
# can open, which no Community setting closes); from a container on another bridge, in; the
# published port. Other containers on the host are compared before and after.
#
# The (b) of the Supabase check (the CLI in its jail) has no counterpart: the start script
# runs on the host and drives Docker directly. Results in var/check-neo4j/<UTC time>/
# (summary.txt and the raw records). Exit 0 green, 1 red. Leaves the store running.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
backend="$repo/app/backend"

# shellcheck source=lib/hugin-poc-network.sh
. "$here/lib/hugin-poc-network.sh"
# shellcheck source=lib/neo4j.sh
. "$here/lib/neo4j.sh"

NETWORK="$HUGIN_POC_NETWORK"
C="$NEO4J_CONTAINER"
QUIET="${NEO4J_CHECK_QUIET:-60}"
PROBE_NETWORK=hugin-poc-neo4j-probe
PROBE=hugin-poc-neo4j-probe
# Hosts the usage report and Neo4j's other calls home would use (strings in the image's
# jars, package 1.3a log): their lookup must fail and be logged.
REPORT_HOSTS=(udc.neo4j.com console.neo4j.io)

# shellcheck source=lib/private-var.sh
source "$here/lib/private-var.sh"
private_var "$repo" || exit 1
out="$repo/var/check-neo4j/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
summary="$out/summary.txt"
fails=0
say() { echo "$*" | tee -a "$summary"; }
pass() { say "PASS  $*"; }
fail() { say "FAIL  $*"; fails=$((fails + 1)); }
note() { say "      $*"; }
section() { say ""; say "== $*"; }
since() { journalctl -k --no-pager -o cat --since "$1" ${2:+--until "$2"} | grep 'HUGIN-POC' || true; }
others() {
  docker ps -a --format '{{.ID}} {{.Names}} {{.State}}' \
    | grep -vE " ($C|$PROBE) " | sort
}

if ip route show default | grep -q .; then routed=yes; else routed=no; fi
say "check-neo4j-offline $(date -u +%FT%TZ), host route out: $routed, quiet window ${QUIET}s"
journalctl -k -n 1 --no-pager >/dev/null 2>&1 \
  || { say "FAIL  the kernel log is not readable: add yourself to the adm group"; exit 1; }
others_before="$(others)"
volumes() { docker volume ls -q --filter dangling=true | sort; }
volumes_before="$(volumes)"

section "stop ($C only)"
"$here/neo4j-down.sh" >"$out/down.out" 2>&1 || { cat "$out/down.out" >&2; fail "neo4j-down.sh"; exit 1; }
pass "$(tail -1 "$out/down.out")"

section "start with the recorders"
docker events --format '{{json .}}' >"$out/events.jsonl" 2>&1 &
events_pid=$!
trap 'kill "$events_pid" 2>/dev/null || true' EXIT
sleep 1
t0="$(date '+%Y-%m-%d %H:%M:%S')"
status=0
"$here/neo4j-up.sh" >"$out/up.out" 2>&1 || status=$?
sleep 2
t1="$(date '+%Y-%m-%d %H:%M:%S')"
kill "$events_pid" 2>/dev/null || true
trap - EXIT
if ((status == 0)); then pass "$(tail -1 "$out/up.out")"; else
  fail "scripts/neo4j-up.sh exit $status: $(tail -1 "$out/up.out")"; exit 1
fi
grep -E '^neo4j |^settings |mem ' "$out/up.out" | while read -r line; do note "$line"; done

section "(a) docker events"
jq -rR 'fromjson? | objects' "$out/events.jsonl" >"$out/events.objects.jsonl"
pulls="$(jq -r 'select(.Type == "image" and .Action == "pull") | .Actor.ID' \
  "$out/events.objects.jsonl")"
if [[ -z "$pulls" ]]; then pass "no image pulled"; else
  fail "images pulled:"; while read -r image; do note "$image"; done <<<"$pulls"
fi
created="$(jq -r --arg c "$C" 'select(.Type == "container" and .Action == "create"
  and .Actor.Attributes.name == $c) | .Actor.ID' "$out/events.objects.jsonl")"
f0=$fails count=0
while read -r id; do
  [[ -n "$id" ]] || continue
  count=$((count + 1))
  joined="$(jq -r --arg id "$id" 'select(.Type == "network" and .Action == "connect"
    and .Actor.Attributes.container == $id) | .Actor.Attributes.name' \
    "$out/events.objects.jsonl" | sort -u | paste -sd, -)"
  [[ "$joined" == "$NETWORK" ]] || fail "$C joined '${joined:-no network (host?)}'"
done <<<"$created"
((count == 1)) || fail "$count containers named $C created during the start, want 1"
((fails > f0)) || pass "$C created once, joined $NETWORK and nothing else"
# The one other container a start may create: the copy of the image's conf (once per image
# id), with no network, never started.
other_created="$(jq -r --arg c "$C" 'select(.Type == "container" and .Action == "create"
  and .Actor.Attributes.name != $c and .Actor.Attributes.name != $c + "_conf")
  | .Actor.Attributes.name' "$out/events.objects.jsonl")"
[[ -z "$other_created" ]] || fail "other containers created during the start: $other_created"
helper="$(jq -r --arg c "${C}_conf" 'select(.Type == "container" and .Action == "create"
  and .Actor.Attributes.name == $c) | .Actor.ID' "$out/events.objects.jsonl")"
if [[ -n "$helper" ]]; then
  started="$(jq -r --arg id "$helper" 'select(.Type == "container" and .Action == "start"
    and .Actor.ID == $id) | .Actor.ID' "$out/events.objects.jsonl")"
  joined="$(jq -r --arg id "$helper" 'select(.Type == "network" and .Action == "connect"
    and .Actor.Attributes.container == $id) | .Actor.Attributes.name' "$out/events.objects.jsonl")"
  if [[ -z "$started$joined" ]]; then pass "${C}_conf (the image's conf copied): never started, no network"
  else fail "${C}_conf started or joined a network: ${joined:-started}"; fi
fi
left=()
while read -r volume; do
  [[ -n "$volume" ]] || continue
  ! docker volume inspect "$volume" >/dev/null 2>&1 || left+=("$volume")
done < <(jq -r 'select(.Type == "volume" and .Action == "create") | .Actor.ID' \
  "$out/events.objects.jsonl")
if ((${#left[@]})); then fail "volumes created during the start and left: ${left[*]}"; else
  pass "no volume left by the start (data, logs, conf: bind mounts)"
fi

section "the container as started"
ip="$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETWORK\").IPAddress}}" "$C")"
docker inspect "$C" >"$out/inspect.json"
expect_inspect() {  # what jq-expression want
  local got
  got="$(jq -r ".[0] | $2" "$out/inspect.json")"
  if [[ "$got" == "$3" ]]; then pass "$1: $got"; else fail "$1: $got (want $3)"; fi
}
expect_inspect "read-only root" '.HostConfig.ReadonlyRootfs' true
expect_inspect "user" '.Config.User' "$(id -u):$(id -g)"
expect_inspect "capabilities dropped" '.HostConfig.CapDrop | join(",")' ALL
expect_inspect "no new privileges" '.HostConfig.SecurityOpt | join(",")' no-new-privileges
expect_inspect "restart policy" '.HostConfig.RestartPolicy.Name' no
expect_inspect "memory limit, swap included" \
  '"\(.HostConfig.Memory) \(.HostConfig.MemorySwap)"' "1342177280 1342177280"
expect_inspect "volumes (none, bind mounts only)" \
  '[.Mounts[] | select(.Type == "volume")] | length' 0
env_names="$(jq -r '.[0].Config.Env[] | split("=")[0]' "$out/inspect.json" | sort | paste -sd' ' -)"
if grep -qwE 'NEO4J_PLUGINS|NEO4JLABS_PLUGINS|EXTENSION_SCRIPT|NEO4J_AUTH|NEO4J_PASSWORD' \
  <<<"$env_names"; then
  fail "environment: $env_names"
else
  pass "no plugin, extension script or password in the environment"
fi
if docker exec "$C" bash -c 'grep -lz "^NEO4J_AUTH=" /proc/[0-9]*/environ 2>/dev/null' \
  | grep -q .; then
  fail "a process in the container has NEO4J_AUTH in its environment"
else
  pass "no process in the container has NEO4J_AUTH in its environment"
fi

section "probes from the container"
probe='p() { local r s; r=$(timeout 4 bash -c "exec 3<>/dev/tcp/$1/$2" 2>&1); s=$?
  if ((s == 0)); then echo open; elif ((s == 124 || s == 143)); then echo timeout
  else echo "${r##*: }"; fi; }'
gateway="$(docker network inspect -f '{{range .IPAM.Config}}{{.Gateway}}{{end}}' "$NETWORK")"
expect() {  # what want got
  if [[ "$3" == "$2" ]]; then pass "$1: $3"; else fail "$1: $3 (want $2)"; fi
}
logged() {  # since direction pattern
  if [[ "$routed" == no && "$2" == out ]]; then
    note "no host route out: the packet stops before the rule, so no log line"
  elif since "$1" | grep -qE "HUGIN-POC $2: .*$3"; then note "logged by HUGIN-POC $2"
  else fail "no HUGIN-POC $2 line for it"; fi
}

t="$(date '+%Y-%m-%d %H:%M:%S')"
# glibc's text for ENETUNREACH (the Supabase database image says "Network unreachable").
expect "neo4j -> 192.0.2.1:80 (TCP out)" "Network is unreachable" \
  "$(docker exec "$C" bash -c "$probe; p 192.0.2.1 80")"
sleep 1; logged "$t" out "SRC=$ip DST=192.0.2.1 .*DPT=80"

for host in github.com "${REPORT_HOSTS[@]}"; do
  t="$(date '+%Y-%m-%d %H:%M:%S')"
  if docker exec "$C" getent hosts "$host" >/dev/null; then
    fail "neo4j -> lookup of $host: resolved"
  else
    pass "neo4j -> lookup of $host: fails"
  fi
  sleep 1; logged "$t" out "SRC=$ip DST=192.0.2.53 .*PROTO=UDP .*DPT=53"
done

for port in 8080 22000; do
  expect "neo4j -> gateway $gateway:$port (INPUT, ufw)" timeout \
    "$(docker exec "$C" bash -c "$probe; p $gateway $port")"
done
expect "neo4j -> its own HTTP port 7474" "Connection refused" \
  "$(docker exec "$C" bash -c "$probe; p 127.0.0.1 7474")"
expect "neo4j -> its own Bolt port 7687 (positive control)" open \
  "$(docker exec "$C" bash -c "$probe; p $ip 7687")"

section "the server reaching out (LOAD CSV)"
# The query runs in the server, so the server's JVM makes the connection: the cut must
# stop it and log it. Through the app's driver and the start script's password helper.
load_csv() {  # url
  (cd "$backend" && env -u NEO4J_PASSWORD -u NEO4J_URI .venv/bin/python - "$1" <<'EOF'
import sys

from neo4j.exceptions import Neo4jError

from hugin.core.secrets import EnvSecrets
from hugin.graph import GraphSettings
from hugin.graph.smoke import open_driver

settings = GraphSettings.from_secrets(EnvSecrets())
# Only the server's own failure to fetch counts as refused: a syntax error, a disabled
# LOAD CSV or a lost connection would pass otherwise (review of 1.3a).
try:
    with open_driver(settings) as driver:
        driver.execute_query("LOAD CSV FROM $url AS row RETURN count(row)", url=sys.argv[1])
except Neo4jError as exc:
    lines = (exc.message or "").splitlines()
    first = lines[0][:160] if lines else ""
    if "Couldn't load the external resource" in first:
        print(f"refused: {first}")
    else:
        print(f"other error {exc.code}: {first}")
except Exception as exc:  # noqa: BLE001 - a line for the summary, not a traceback
    print(f"no answer: {type(exc).__name__}")
else:
    print("fetched")
EOF
  )
}
t="$(date '+%Y-%m-%d %H:%M:%S')"
result="$(load_csv http://192.0.2.1/hugin-probe.csv)"
if [[ "$result" == refused:* ]]; then pass "LOAD CSV http://192.0.2.1/: $result"; else
  fail "LOAD CSV http://192.0.2.1/: $result"
fi
sleep 1; logged "$t" out "SRC=$ip DST=192.0.2.1 .*DPT=80"
t="$(date '+%Y-%m-%d %H:%M:%S')"
result="$(load_csv http://example.com/hugin-probe.csv)"
if [[ "$result" == refused:* ]]; then pass "LOAD CSV http://example.com/: $result"; else
  fail "LOAD CSV http://example.com/: $result"
fi
sleep 1; logged "$t" out "SRC=$ip DST=192.0.2.53 .*PROTO=UDP .*DPT=53"

section "in, from another bridge"
cleanup() {
  # -v: the image declares /data and /logs as volumes, and rm -f leaves them otherwise.
  docker rm -f -v "$PROBE" >/dev/null 2>&1 || true
  docker network rm "$PROBE_NETWORK" >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup
docker network create -o com.docker.network.bridge.name=br-hugin-n4jprb "$PROBE_NETWORK" \
  >/dev/null
docker run -d --rm --pull never --name "$PROBE" --network "$PROBE_NETWORK" \
  --user "$(id -u):$(id -g)" --cap-drop ALL --entrypoint bash "$NEO4J_IMAGE_ID" \
  -c 'sleep 120' >/dev/null
t="$(date '+%Y-%m-%d %H:%M:%S')"
expect "other bridge -> neo4j $ip:7687 (in)" timeout \
  "$(docker exec "$PROBE" bash -c "$probe; p $ip 7687")"
sleep 1
if since "$t" | grep -qE "HUGIN-POC in: .*DST=$ip .*DPT=7687"; then
  note "logged by HUGIN-POC in"
else
  note "not logged: Docker's raw rule for the container's address dropped it first"
fi
docker network connect "$NETWORK" "$PROBE"
expect "the same container on $NETWORK -> neo4j (positive control)" open \
  "$(docker exec "$PROBE" bash -c "$probe; p $ip 7687")"
cleanup
trap - EXIT

section "published"
listening="$(ss -ltnH "sport = :$NEO4J_PORT" | awk '{ print $4 }' | sort -u | paste -sd' ' -)"
expect "listening on port $NEO4J_PORT" "127.0.0.1:$NEO4J_PORT" "$listening"
published="$(docker port "$C" | paste -sd' ' -)"
expect "docker port" "7687/tcp -> 127.0.0.1:$NEO4J_PORT" "$published"
http="$(ss -ltnH "sport = :54631" | awk '{ print $4 }' | paste -sd' ' -)"
expect "port 54631 (reserved for HTTP, off)" "" "$http"

section "(c) HUGIN-POC log, the start and a quiet window"
# The probes above log lines of their own. So two windows: the start (before the first
# probe), and a quiet stretch after the last one, opened once a lookup the probes left
# pending (Docker's resolver waits 10 s for an answer) can no longer log.
sleep 15
t_quiet="$(date '+%Y-%m-%d %H:%M:%S')"
note "waiting ${QUIET}s with nothing running against the store"
sleep "$QUIET"
t_quiet_end="$(date '+%Y-%m-%d %H:%M:%S')"
since "$t0" "$t1" >"$out/kernel-start-all.txt"
since "$t_quiet" "$t_quiet_end" >"$out/kernel-quiet-all.txt"
# Anything from the store's address is the store; other lines (the Supabase stack, if it
# runs) are kept in the *-all records.
grep -F "SRC=$ip " "$out/kernel-start-all.txt" >"$out/kernel-start.txt" || true
grep -F "SRC=$ip " "$out/kernel-quiet-all.txt" >"$out/kernel-quiet.txt" || true
for record in kernel-start kernel-quiet; do
  if [[ -s "$out/$record.txt" ]]; then
    fail "$record: the store tried to reach out $(wc -l <"$out/$record.txt") times:"
    sed -E 's/.*HUGIN-POC (in|out): IN=([^ ]*) OUT=([^ ]*).* SRC=([^ ]*) DST=([^ ]*).*PROTO=([A-Z]+).*DPT=([0-9]+).*/\1 \4 -> \5 \6\/\7/' \
      "$out/$record.txt" | sort | uniq -c | while read -r line; do note "$line"; done
  else
    pass "$record: no attempt to reach out"
  fi
done

if [[ "$(others)" == "$others_before" ]]; then
  pass "other containers untouched: $(grep -c . <<<"$others_before"), same ids and states"
else
  fail "other containers changed during the check"
  diff <(echo "$others_before") <(others) | sed 's/^/      /' | tee -a "$summary"
fi

new_volumes="$(comm -13 <(echo "$volumes_before") <(volumes) | paste -sd' ' -)"
if [[ -z "$new_volumes" ]]; then pass "no volume left behind by the check"; else
  fail "volumes left behind: $new_volumes"
fi

section "result"
if ((fails)); then say "RED   $fails failed, see $out"; exit 1; fi
say "GREEN $out"
