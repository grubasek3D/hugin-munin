# The Docker network behind the hugin_poc cut, shared by every start script whose
# containers join it: scripts/supabase-up.sh (the Supabase stack, package 0.7) and
# scripts/neo4j-up.sh (the graph store, package 1.3a). Sourced, not run.
#
# The firewall unit hugin-poc-firewall (deploy/devbox/) matches the bridge by its name,
# br-hugin-poc, so every container on this network is behind the cut, and only those.
# hugin_poc_network makes the network if it is missing and refuses one that differs from
# what it would make; a script that sources this file calls it after checking the unit.

HUGIN_POC_NETWORK=supabase_network_hugin_poc
HUGIN_POC_BRIDGE=br-hugin-poc
HUGIN_POC_UNIT=hugin-poc-firewall.service
# Every container gets a DNS server off the host's loopback: with the host's resolver on
# 127.0.0.53, Docker's embedded resolver would forward a lookup from the host's namespace,
# past the cut. From the container's namespace the lookup crosses the bridge and is
# rejected and logged.
HUGIN_POC_DNS=192.0.2.53
# The network as the checks expect it: bridge name, IPv6, masquerade, default host address.
HUGIN_POC_NETWORK_WANT="$HUGIN_POC_BRIDGE false false 127.0.0.1"

hugin_poc_network() {
  local have
  if ! docker network inspect "$HUGIN_POC_NETWORK" >/dev/null 2>&1; then
    # - host_binding_ipv4: a port published with no address of its own is published on
    #   127.0.0.1 only, not on 0.0.0.0 and [::]: only devbox itself connects to the stack.
    # - No masquerade: should the cut ever be missing, the stack's packets would still leave
    #   without the host's address, so no answer could find its way back.
    docker network create --driver bridge \
      --opt com.docker.network.bridge.name="$HUGIN_POC_BRIDGE" \
      --opt com.docker.network.bridge.enable_ip_masquerade=false \
      --opt com.docker.network.bridge.host_binding_ipv4=127.0.0.1 \
      "$HUGIN_POC_NETWORK" >/dev/null || return 1
    echo "${0##*/}: created $HUGIN_POC_NETWORK on bridge $HUGIN_POC_BRIDGE"
  fi
  have="$(docker network inspect --format \
    '{{index .Options "com.docker.network.bridge.name"}} {{.EnableIPv6}} {{index .Options "com.docker.network.bridge.enable_ip_masquerade"}} {{index .Options "com.docker.network.bridge.host_binding_ipv4"}}' \
    "$HUGIN_POC_NETWORK")" || return 1
  if [[ "$have" != "$HUGIN_POC_NETWORK_WANT" ]]; then
    echo "${0##*/}: $HUGIN_POC_NETWORK is not as this script makes it (bridge, IPv6," \
      "masquerade, host address: '$have', want '$HUGIN_POC_NETWORK_WANT'): stop the" \
      "Supabase stack and Neo4j (scripts/neo4j-down.sh), remove the network" \
      "(docker network rm $HUGIN_POC_NETWORK) and start again" >&2
    return 1
  fi
}
