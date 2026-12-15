#!/usr/bin/env bash
# The offline-start test of the hugin_poc stack at its boundary (package 0.7): the stack is
# stopped (this project only) and started again through scripts/supabase-up.sh, with three
# recorders, then the cut is probed on the fresh stack. Green means the stack started with
# no path out.
#
#   scripts/check-supabase-offline.sh
#
# (a) `docker events` for the whole start: any image pull is red, and so is a container of
#     the project that joins any network but supabase_network_hugin_poc, or none (host).
# (b) the CLI runs in its network jail (deploy/devbox/supabase-jail) under strace: any
#     connection it tries beyond Docker's socket and the two bridged ports is red.
# (c) the kernel log of the HUGIN-POC chain during the start: every line is the stack trying
#     to reach out (blocked); each is red until it is named and switched off.
# Then the probes, from the database container: TCP and DNS out, the host's ports on the
# bridge's gateway; from a container on another bridge, in; the published ports. The probe
# from another machine on the LAN is separate ([lan], .ai/logs/poc/00-phase-0.md).
#
# It runs with the network on or off and asserts the same; with the host having no route
# out, a probe going out cannot reach the rule, which the summary says. Results in
# var/check-supabase/<UTC time>/ (summary.txt and the raw records). Exit 0 green, 1 red.
#
# The check also compares the containers of the other Supabase stack on this host before and
# after. Its project id has no default: set OTHER_SUPABASE_PROJECT_ID (from your own untracked
# shell setup). Unset, empty or blank, the script is red at once and touches nothing. It is
# also red when that stack shows no container before the run (a mistyped id, or the other
# stack is stopped): the guard cannot see the stack it protects, so it must not pass.
set -euo pipefail

other_id="${OTHER_SUPABASE_PROJECT_ID:-}"
if [[ -z "${other_id//[[:space:]]/}" ]]; then
  echo "FAIL  OTHER_SUPABASE_PROJECT_ID is not set: the check cannot tell whether the other" \
    "Supabase stack on this host stayed untouched. Set it to that stack's project id." >&2
  exit 1
fi

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
cli="$repo/tools/supabase/supabase"

PROJECT=hugin_poc
NETWORK=supabase_network_hugin_poc
DB=supabase_db_hugin_poc
PROBE_NETWORK=hugin-poc-probe
PROBE=hugin-poc-probe

# shellcheck source=lib/private-var.sh
source "$here/lib/private-var.sh"
private_var "$repo" || exit 1
out="$repo/var/check-supabase/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
summary="$out/summary.txt"
fails=0
say() { echo "$*" | tee -a "$summary"; }
pass() { say "PASS  $*"; }
fail() { say "FAIL  $*"; fails=$((fails + 1)); }
note() { say "      $*"; }
section() { say ""; say "== $*"; }
since() { journalctl -k --no-pager -o cat --since "$1" ${2:+--until "$2"} | grep 'HUGIN-POC' || true; }

if ip route show default | grep -q .; then routed=yes; else routed=no; fi
say "check-supabase-offline $(date -u +%FT%TZ), host route out: $routed"
# The other Supabase stack on this host, which holds another project's database (its project
# id is in OTHER_SUPABASE_PROJECT_ID, checked at the top): read only.
other_stack() { docker ps --filter "name=_${OTHER_SUPABASE_PROJECT_ID}" --format '{{.Names}} {{.ID}}' | sort; }
other_stack_before="$(other_stack)"
if [[ -z "$other_stack_before" ]]; then
  fail "no container of the other stack on this host matches OTHER_SUPABASE_PROJECT_ID:" \
    "the id is wrong or that stack is stopped, so the guard cannot see the stack it protects"
  exit 1
fi

section "stop ($PROJECT only)"
"$cli" stop >"$out/stop.out" 2>&1 || { cat "$out/stop.out" >&2; fail "supabase stop"; exit 1; }
pass "stopped"

section "start with the recorders"
docker events --format '{{json .}}' >"$out/events.jsonl" 2>&1 &
events_pid=$!
trap 'kill "$events_pid" 2>/dev/null || true' EXIT
sleep 1
t0="$(date '+%Y-%m-%d %H:%M:%S')"
status=0
SUPABASE_JAIL_TRACE="$out/cli.strace" "$here/supabase-up.sh" >"$out/up.out" 2>&1 || status=$?
sleep 2
t1="$(date '+%Y-%m-%d %H:%M:%S')"
kill "$events_pid" 2>/dev/null || true
trap - EXIT
if ((status == 0)); then pass "$(tail -1 "$out/up.out")"; else
  fail "scripts/supabase-up.sh exit $status: $(tail -1 "$out/up.out")"; exit 1
fi

restarting="$(docker ps -q --filter "label=com.supabase.cli.project=$PROJECT" \
  | xargs -r docker inspect --format '{{.Name}} {{.HostConfig.RestartPolicy.Name}}' \
  | awk '$2 != "no" { print $1 }' | paste -sd' ' -)"
if [[ -z "$restarting" ]]; then pass "no container restarts by itself at boot"; else
  fail "containers with a restart policy: $restarting"
fi

section "(a) docker events"
jq -rR 'fromjson? | objects' "$out/events.jsonl" >"$out/events.objects.jsonl"
pulls="$(jq -r 'select(.Type == "image" and .Action == "pull") | .Actor.ID' \
  "$out/events.objects.jsonl")"
if [[ -z "$pulls" ]]; then pass "no image pulled"; else
  fail "images pulled:"; while read -r image; do note "$image"; done <<<"$pulls"
fi
created="$(jq -r --arg p "$PROJECT" 'select(.Type == "container" and .Action == "create")
  | select(.Actor.Attributes["com.supabase.cli.project"] == $p
      or (.Actor.Attributes.name | endswith("_" + $p)))
  | .Actor.ID + " " + .Actor.Attributes.name' "$out/events.objects.jsonl")"
f0=$fails count=0
while read -r id name; do
  [[ -n "$id" ]] || continue
  count=$((count + 1))
  joined="$(jq -r --arg id "$id" 'select(.Type == "network" and .Action == "connect"
    and .Actor.Attributes.container == $id) | .Actor.Attributes.name' \
    "$out/events.objects.jsonl" | sort -u | paste -sd, -)"
  [[ "$joined" == "$NETWORK" ]] || fail "$name joined '${joined:-no network (host?)}'"
done <<<"$created"
((count > 0)) || fail "no $PROJECT container created during the start"
((fails > f0)) || pass "$count containers created, each joined $NETWORK and nothing else"

section "(b) the CLI in its jail"
f0=$fails
# Every IP target the CLI's processes tried, whatever the result (a connect can be
# <unfinished ...> in the trace), and every unix socket with its result.
{
  grep -oE 'connect\([0-9]+, \{sa_family=AF_INET6?, [^}]*\}' "$out/cli.strace" \
    | sed -E 's/^connect\([0-9]+, //' || true
  grep -oE 'connect\([0-9]+, \{sa_family=AF_UNIX, [^}]*\}, [0-9]+\) = -?[0-9]+( [A-Z]+)?' \
    "$out/cli.strace" | sed -E 's/^connect\([0-9]+, //; s/, [0-9]+\) = / = /' || true
} | sort | uniq -c >"$out/cli.connects.txt"
while read -r n target; do
  case "$target" in
    *'sun_path="/var/run/docker.sock"} = 0' | *'sun_path="/run/docker.sock"} = 0') ;;
    *'sun_path="/run/hugin-poc/ports/5462'[12]'.sock"} = 0') ;;
    *'sin_port=htons(5462'[12]'), sin_addr=inet_addr("127.0.0.1")}') ;;
    *'sa_family=AF_UNIX'*' = -1 ENOENT') note "tried, nothing there: $target" ;;
    *) fail "the CLI tried: $target ($n times)" ;;
  esac
done <"$out/cli.connects.txt"
grep -q 'docker.sock"} = 0' "$out/cli.connects.txt" \
  || fail "no connect to docker.sock in the trace: it saw nothing"
if grep -qE '(sendto|sendmsg)\(.*htons\(53\)' "$out/cli.strace"; then
  fail "the CLI sent a DNS query"
fi
((fails > f0)) \
  || pass "the CLI reached Docker's socket and the bridged ports 54621, 54622 only"

section "(c) HUGIN-POC log during the start"
since "$t0" "$t1" >"$out/kernel-start.txt"
if [[ -s "$out/kernel-start.txt" ]]; then
  fail "the stack tried to reach out $(wc -l <"$out/kernel-start.txt") times:"
  sed -E 's/.*HUGIN-POC (in|out): IN=([^ ]*) OUT=([^ ]*).* SRC=([^ ]*) DST=([^ ]*).*PROTO=([A-Z]+).*DPT=([0-9]+).*/\1 \4 -> \5 \6\/\7/' \
    "$out/kernel-start.txt" | sort | uniq -c | while read -r line; do note "$line"; done
else
  pass "no attempt to reach out"
fi

section "probes on the fresh stack"
probe='p() { local r s; r=$(timeout 4 bash -c "exec 3<>/dev/tcp/$1/$2" 2>&1); s=$?
  if ((s == 0)); then echo open; elif ((s == 124 || s == 143)); then echo timeout
  else echo "${r##*: }"; fi; }'
gateway="$(docker network inspect -f '{{range .IPAM.Config}}{{.Gateway}}{{end}}' "$NETWORK")"
db_ip="$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETWORK\").IPAddress}}" "$DB")"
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
expect "db -> 192.0.2.1:80 (TCP out)" "Network unreachable" \
  "$(docker exec "$DB" bash -c "$probe; p 192.0.2.1 80")"
sleep 1; logged "$t" out 'DST=192.0.2.1 .*DPT=80'

t="$(date '+%Y-%m-%d %H:%M:%S')"
if docker exec "$DB" getent hosts github.com >/dev/null; then
  fail "db -> lookup of github.com: resolved"
else
  pass "db -> lookup of github.com: fails"
fi
sleep 1; logged "$t" out 'DST=192.0.2.53 .*PROTO=UDP .*DPT=53'
expect "db -> lookup of kong (inside the stack)" yes \
  "$(docker exec "$DB" getent hosts kong >/dev/null && echo yes || echo no)"

for port in 8080 22000; do
  expect "db -> gateway $gateway:$port (INPUT, ufw)" timeout \
    "$(docker exec "$DB" bash -c "$probe; p $gateway $port")"
done

image="$(docker inspect -f '{{.Config.Image}}' "$DB")"
cleanup() {
  docker rm -f "$PROBE" >/dev/null 2>&1 || true
  docker network rm "$PROBE_NETWORK" >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup
docker network create -o com.docker.network.bridge.name=br-hugin-probe "$PROBE_NETWORK" \
  >/dev/null
docker run -d --rm --name "$PROBE" --network "$PROBE_NETWORK" --entrypoint bash "$image" \
  -c 'sleep 120' >/dev/null
t="$(date '+%Y-%m-%d %H:%M:%S')"
expect "other bridge -> db $db_ip:5432 (in)" timeout \
  "$(docker exec "$PROBE" bash -c "$probe; p $db_ip 5432")"
# Docker drops a packet for a container's address from any other interface in its raw
# table, before conntrack and FORWARD (direct-routing protection), so HUGIN-POC in is the
# layer behind it and usually sees nothing.
sleep 1
if since "$t" | grep -qE "HUGIN-POC in: .*DST=$db_ip .*DPT=5432"; then
  note "logged by HUGIN-POC in"
else
  note "not logged: Docker's raw rule for the container's address dropped it first"
fi
docker network connect "$NETWORK" "$PROBE"
expect "the same container on $NETWORK -> db (positive control)" open \
  "$(docker exec "$PROBE" bash -c "$probe; p $db_ip 5432")"
cleanup
trap - EXIT

published="$(ss -ltnH | awk '{ print $4 }' | grep -E ':546[0-9]{2}$' | sort -u | paste -sd' ' -)"
if [[ -n "$published" && -z "$(tr ' ' '\n' <<<"$published" | grep -v '^127\.0\.0\.1:')" ]]
then pass "published ports on loopback only: $published"
else fail "published ports: ${published:-none}"
fi

if [[ "$(other_stack)" == "$other_stack_before" ]]; then
  pass "the other stack on this host untouched: $(grep -c . <<<"$other_stack_before") containers, same ids"
else
  fail "the other stack on this host changed during the check"
fi

section "result"
if ((fails)); then say "RED   $fails failed, see $out"; exit 1; fi
say "GREEN $out"
