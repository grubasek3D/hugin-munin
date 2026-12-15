# deploy/devbox — the network jail (topology 1 on the dev machine)

The app and the model server run with no network; the app reaches the model only over a unix socket, and the graph store (1.3a) and the database (retrieval step 5) only through a bridge to each one's port. Package 0.5, verified 2026-10-20 (`.ai/logs/poc/00-phase-0.md`).

```
deploy/devbox/hugin-jail python -m hugin ping
deploy/devbox/hugin-jail pytest -m egress
deploy/devbox/hugin-jail pytest -m smoke
```

`pytest -m egress` runs the jail checks (`tests/test_jail.py`) and the canary test (`tests/test_canary.py`, package 0.8). Run the suite with `scripts/egress-run.sh` from the repository root: after the jailed run it counts canary markers, on the host, in the model router's journal and the store containers' logs since the run's start (user decision P8, 2026-11-14); the names of those servers are in `server-logs.conf`.

`scripts/check-fresh-install.sh` (package 0.6) runs a fresh clone through the offline install and these tests in one jail unit, the clone in the jail's own `/tmp`.

- `jail.conf` — the jail as systemd unit settings. `hugin-jail` passes each line to `systemd-run --user` as a property, with `%t` replaced by `$XDG_RUNTIME_DIR`; a long-running unit (the API, phase 3) can take the same lines as a drop-in.
- `server-logs.conf` — the router's unit and the containers whose logs `scripts/egress-run.sh` reads after an egress run (names of this host, kept out of code).
- `hugin-jail` — runs one command in a transient user unit with those settings, in `app/backend` of this checkout, with its `.venv` first on `PATH`. `HUGIN_` variables from the caller's environment are passed in and win over `jail.conf`, except `HUGIN_REQUIRE_NO_NETWORK` and `HUGIN_EGRESS_ALLOW`, which only `jail.conf` sets; nothing else is. Model keys come from `app/backend/.env`. It also bridges the graph store's Bolt port (package 1.3a, below) and the database's port (retrieval step 5) into the jail for the length of the command. The unit has a name (`hugin-jail-<pid>-<suffix>`) and the script stops it when it exits: a Ctrl-C ends `systemd-run --wait` but not the unit it started. `--serve PORT` adds the one way in (below).

## What the jail is

- `PrivateNetwork=yes`: own network namespace with only `lo`. No route out, no DNS, and `127.0.0.1` is not the host's loopback. `IPAddressDeny=` is a silent no-op in a user unit.
- `/run`, `/tmp` and `/home` emptied (`TemporaryFileSystem=/run`, `PrivateTmp=yes`, `ProtectHome=tmpfs`). A path-based unix socket crosses network namespaces, and daemons that act on the network for whoever reaches them listen there: docker, the session bus (through it `systemd-run --user`, a process outside the jail), the system bus, avahi (`.local` names), resolved, gpg's dirmngr. With `PrivateNetwork=` alone all of them were reachable.
- Read-only outside the app's stores (security audit F1, user decision P6, 2026-11-14): `ProtectSystem=strict` makes the whole file system read-only, and `hugin-jail` makes the checkout's `var/` writable again (`ReadWritePaths=`, added at run time like the bridges; `var/` is made 0700 when missing, and one that group or others may use is refused before the unit starts, user decision 11 of 2026-12-12: `chmod 700 var`), except the host-side records under it (`HOST_STATE` in `hugin-jail`): `var/neo4j` and `var/supabase-cli`, which host-side tools write and the graph store's container reads at its next start, and since 2026-11-15 (security audit SA2 G4, user decision D137) `var/fetch` (the browser download's hash list and the package files from before it) and the offline checks' evidence, `var/check-supabase`, `var/check-neo4j`, `var/evidence-0.7`, and `var/check-embed-router` (user decision D151: its jailed probe prints the embedders' vectors and the host writes them). `hugin-jail` makes each missing one on the host (mode 0700) before the unit starts and passes it without a leading `-`, so the read-only rule always applies: with `ReadOnlyPaths=-` systemd skipped a missing one, and a jailed process could make it writable (SEC2 test). It refuses one that is a symbolic link or not a directory. So a jailed process cannot write what the host runs later with the network (the git hooks, the `.venv`, `deploy/`, `scripts/`) or the user's `.env`. Nothing beside the checkout is in reach (user decision D133, 2026-11-15): `hugin-jail` mounts an empty read-only tmpfs on the checkout's parent directory and binds the checkout back (`TemporaryFileSystem=PARENT:ro`, `BindReadOnlyPaths=CHECKOUT`, added at run time because only it knows the path), so `jail.conf` names no other directory and one made there later is hidden too; it refuses a checkout directly under `/`. A command that needs a path beside the checkout does not find it in the jail. `/dev/shm` is a tmpfs of the jail's own and `PrivateIPC=yes` gives it its own System V IPC objects and message queues (`PrivateIPC=` alone leaves `/dev/shm` shared). `ProtectControlGroups=yes` keeps the user's cgroup tree read-only (otherwise a jailed process could freeze or limit the user's other services, the model router among them). The jail sets `PYTHONDONTWRITEBYTECODE=1` and `PYTEST_ADDOPTS=-pno:cacheprovider`, so pytest needs no new flag. The part of `hugin-jail` inside the jail refuses to run when the checkout is writable, `var/` is not, a host-side record is missing or writable, or the parent shows anything but the checkout (it counts what it sees there, never names it), as it does for the network; inside, `JAIL_CHECKOUT` names the checkout. `tests/test_jail.py` checks the same from inside. A long-running unit takes the same lines (`jail.conf`'s header says how).
- Devices and kernel tunables (security audit SA2 G2, user decision D135, 2026-11-15): `PrivateDevices=yes` gives the jail a `/dev` of its own with the pseudo-devices only (`null`, `zero`, `full`, `random`, `urandom`, `tty`, `ptmx`): no camera, sound card, GPU, `/dev/kvm` or `/dev/rfkill`, which the user's rights would otherwise open. The terminals under `/dev/pts` are still the host's, the user's own writable (no keystroke injection: `TIOCSTI` is off). `ProtectKernelTunables=yes` makes `/sys` with every file system under it (the FUSE connections among them) and `/proc/sys` read-only. Playwright's headless Chromium runs under both (`scripts/e2e.sh`; the last recorded run passed all 7 tests).
- User namespace, socket families, core dumps (review L5, security audit F7, user decision 11 of 2026-12-12): `PrivateUsers=yes` names the user namespace that a user unit gets anyway (the user's own ids mapped to themselves, nothing else); it is what keeps a jailed process out of `/proc/PID/root`, `environ` and the `fd` links of the user's other processes, which run under the same user id. `RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK` refuses every other socket family with `EAFNOSUPPORT` (`AF_INET6`, `AF_VSOCK`, which opens on devbox, `AF_PACKET`, `AF_ALG` among them): unix sockets for the model's socket, the bridges and the API's socket, IPv4 for the jail's own `127.0.0.1`, netlink for the tests that run `ip` and `iptables` in namespaces of their own; it is kept for them and is not free, because a jailed process can open a user and network namespace of its own and reach the kernel's netfilter and routing netlink interfaces there (attack surface that needs a kernel bug), and "the app does not need it" rests on a probe of a jail without it, not on an end-to-end run, because the end-to-end run was made with it allowed (the reasons in detail are next to the setting in `jail.conf`). `AF_INET6` left the list on 2026-12-13: nothing in the jail uses IPv6, so an `[IPv6]:port` entry on the jail's allow-list would not work. `SystemCallArchitectures=native` closes the 32-bit system-call table, which that filter does not cover. `LimitCORE=0`: no core dump, and no process can raise the limit. devbox pipes dumps to apport, which skips a process in another mount namespace. The `--serve` proxy gets all four settings. `tests/test_jail.py` checks each from inside; on 2026-12-12 they and `tests/test_stack_cut.py` passed in a jail started from a worktree, and a Playwright probe loaded a page from the jail's loopback in the headless shell. On 2026-12-13 the same passed with the three families, and so did the whole unit suite. On commit `9445c2f`, with the three families, the jail tests passed (81, the model ping deselected), the end-to-end suite passed (7 tests, no screenshot, trace or page snapshot left), `scripts/check-explorer-api.sh` ended with exit 0, and `scripts/egress-run.sh` (start 2026-12-13 02:32:07 UTC) passed 85 tests with 0 marker lines.
- The way out to the model: the model router's socket directory, bound read-only to `/run/hugin/model`. `config/models.offline.toml` and `HUGIN_EGRESS_ALLOW` name `/run/hugin/model/router.sock`. A `--serve` run (below) does not get it.
- The way to the graph store (1.3a): `127.0.0.1:54630` inside the jail is a `socat` listener that forwards to a unix socket, `/run/hugin/ports/54630.sock` (bound read-only from a temporary directory under `$XDG_RUNTIME_DIR`), and on the host a second `socat` forwards that socket to `127.0.0.1:54630`, the store's published port. Both live as long as the command, as in `supabase-jail`. `HUGIN_EGRESS_ALLOW` names `127.0.0.1:54630`; no other port of the host is in reach. A long-running unit (the API, phase 3) needs the host side as a unit of its own.
- The way to the database (retrieval step 5, 2026-10-27): the same bridge for the `hugin_poc` stack's Postgres, `127.0.0.1:54622`, on the allow-list too; `PORTS=(54630 54622)` in `hugin-jail`, and `SERVE_PORTS=(54622)` for a `--serve` run (below). The part of `hugin-jail` inside the jail bridges each port whose host side it finds bound in. The app connects only through `hugin.retrieval.store.connect`, which checks the allow-list itself (libpq connects from C, past the in-process guard). After a change to the bridges, run `pytest -m egress` in the jail (`tests/test_jail.py` pins the bridged ports and the listeners) and `scripts/check-supabase-offline.sh`.
- `HUGIN_REQUIRE_NO_NETWORK=true`: the app refuses to start if it sees any interface but `lo`. systemd 255 drops `PrivateNetwork=` in a user unit with only a log line when it cannot set it up, and an `ExecStartPre=` is enough to cause that. A unit that uses these settings gets no `ExecStartPre=`.

## The way in: the explorer API (step EX-API, 2026-11-14)

The case explorer's read-only API (`hugin/api/`) runs in the jail and is reached through a unix socket of the user's, `$XDG_RUNTIME_DIR/hugin-api-PORT.sock`, mode 0600 (security audit SA2 G1, user decision D134, 2026-11-15): on devbox only the user (and root) can connect. Before, a TCP listener on the host's loopback answered every local account and process. From the repository root (`RUN_ID` is the run named in `testdata/retrieval/explorer-run.txt`, the one place the explorer's run id is kept):

```
scripts/explorer-api.sh RUN_ID          # Ctrl-C stops it
scripts/explorer-api.sh RUN_ID --port 54681
scripts/check-explorer-api.sh RUN_ID    # the way in, checked from the host
```

On devbox: `curl --unix-socket /run/user/1000/hugin-api-54680.sock http://127.0.0.1:54680/api/health`. To look at the page on devbox, in Brave, use `scripts/explorer-view.sh RUN_ID` (user decision D149, below). There is no other way to look at it: the SSH tunnel from another machine that D86 chose needs an SSH server on devbox, which has none, so it never worked, and it left the rules on 2026-12-12 (user decision 11).

- The argument is a run of the retrieval sheet under `var/retrieval/`; it names the case. The API starts only on a fresh run (`.ai/rules/backend.md`, the explorer API) and needs the database stack up: it lists the store's ready indexes once at start, through the jail's 54622 bridge. It calls no model.
- `explorer-api.sh` runs `hugin-jail --serve PORT python -m hugin api --run RUN_ID --uds /run/hugin/api/api.sock`. `--serve` makes a directory under `$XDG_RUNTIME_DIR` (`hugin-api.*`) and binds it writable at `/run/hugin/api` in the jail, where the API makes its socket. On the host, a transient socket unit `hugin-api-bridge-PORT.socket` listens on `$XDG_RUNTIME_DIR/hugin-api-PORT.sock` (`SocketMode=0600`, removed when the unit stops) and starts `systemd-socket-proxyd` at the first connection, in `hugin-api-bridge-PORT.service`: no network, the jail's walls (`jail.conf` without the model's socket and the app's variables; the checkout's parent empty and the checkout not bound back), only that directory bound in, read-only. A socket swapped for a symbolic link by a jailed process resolves behind those walls, so it reaches no daemon (a `socat` on the host would follow it to docker or the session bus). The script stops both units and the jail's unit and removes the directory when it exits.
- The serving unit (user decision D136, 2026-11-15, SA2 G3) gets neither the model's socket nor the Bolt bridge, only the database's (54622): the API lists the store's ready indexes once at start and calls no model. Its allow-list (`HUGIN_EGRESS_ALLOW`) is `jail.conf`'s as it is; what it cannot reach is not bound in.
- One `--serve` per port: a second one finds the unit name taken and stops. The port is the only setting: it names the socket and is the port `explorer-view.sh` bridges on the host's loopback; 54680 is in this repository's range.
- The API answers only to `127.0.0.1` and `localhost` as host, takes GET and HEAD only, and serves the built frontend (`app/frontend/dist/hugin-explorer/browser`) at `/` when it exists. Its access log (method, path, status) goes to the terminal; paths hold ids and offsets, never case text.

### The explorer page (step EX-UI, 2026-11-14)

One view: the key's facts; a click on one shows each cited source fragment with the quote marked and, beside it, the top-k procedure clauses of the stored retrieval run with the key's gold clause marked. The API serves the built page on its own origin. On devbox, in the desktop session, from the repository root (user decision D149, 2026-11-15):

```
scripts/fe npm run build
scripts/explorer-view.sh RUN_ID
```

`explorer-view.sh` starts the API as `explorer-api.sh` does (in the jail, on the user's socket, mode 0600), opens a temporary TCP bridge on the host from `127.0.0.1:54680` to that socket (`socat`; the socket is systemd's, in the user's runtime directory, which the jail cannot reach or swap), and starts Brave (`/usr/bin/brave-browser`) on `http://127.0.0.1:54680/` with a profile in a fresh directory under `$XDG_RUNTIME_DIR`. **While it runs, every local account and process can reach the API on `127.0.0.1:54680`, and the API has no login**: short and supervised (D149); the script says so when the bridge opens. Closing Brave, Enter in the terminal or Ctrl-C closes the bridge, stops the API and removes the profile; the script then checks that nothing listens on 54680 and the socket is gone. `--no-browser` starts the API and the bridge alone (tests).

- Brave's switches: no first run, no default-browser check, no sync, `--password-store=basic` (the user's keyring is not touched), and off where a switch exists: background networking, component updates, the Tor client's updater, crash reports, domain reliability reports, hyperlink-auditing pings and the metrics upload. Brave's own usage ping and P3A have no switch, and Brave itself runs on the host with the network: the page sends nothing off its origin (the policy below), the browser may.
- The API takes `127.0.0.1:54680` as host: `TrustedHostMiddleware` compares the name, not the port.

- Build before starting: the API mounts the page only if `index.html` exists when it starts. A rebuild while it runs shows on the next reload (the page's files are sent with `Cache-Control: no-cache`).
- The page says where its data comes from: a synthetic case, "fakty z klucza, nie z modelu", and the run id, variant and search of the clauses (a stored run, not a live search). A gold clause outside the top k shows as missed, with its rank. The two ranks keep their own labels and rules: the clause rank (the first gold clause among the distinct clauses the chunks map to) and the strict chunk rank (the first chunk that covers at least half of the shorter span).
- The page has no routes (`/` only) and reads the API's base path from `config.json` (`/api`), served beside it.
- Every answer carries a content security policy: scripts, styles, images, fonts and calls from this origin only, nothing inline, no frame, no form target, and Trusted Types for the DOM's script sinks (`require-trusted-types-for 'script'`, user decision D155, P45: a plain string into `innerHTML` or a script's text is refused). The build keeps `inlineCritical` off, and no component declares styles, so the page needs nothing inline (`app/frontend/README.md`).
- `scripts/check-explorer-api.sh RUN_ID` checks the page too: `/` gives the built `index.html` with the policy, the page holds no inline script, style or handler and no other origin, each file it names loads with the policy and its type, and the page's own calls mark every quote of the key and rank every fact with a gold clause.
- Agents cannot click a browser on devbox: the page is tested in jsdom (`scripts/fe npm test`) and in Playwright's headless Chromium inside the jail (`scripts/e2e.sh RUN_ID`, step PW1; the API then listens on the jail's own loopback, not on the host's). The user's visual check, through `explorer-view.sh`, is pending.

## The model side

Lives in the model server's own repository on devbox, outside this checkout (its README, section "No network"):

- `home-llm-router-jail.service` — the router in the same jail, listening on `$XDG_RUNTIME_DIR/home-llm/router.sock`. Enabled at login since 2026-10-20.
- `home-llm-bridge@8081.socket` — `127.0.0.1:8081` for host tools and other local clients on the same machine, bridged to the socket by `systemd-socket-proxyd`, which has no network either.

Back to the plain router (it stops the jailed one and the bridge), and to the jail again:

```
systemctl --user start home-llm-router

systemctl --user start home-llm-router-jail
systemctl --user start home-llm-bridge@8081.socket
```

## The database stack, `hugin_poc` (package 0.7)

The Supabase stack reaches no network beyond its own Docker bridge, permanently, and its ports are on `127.0.0.1` only. What a container sends to the host's own addresses is stopped by the host's firewall, not by this cut. Verified 2026-10-22 (`.ai/logs/poc/00-phase-0.md`).

```
sudo bash deploy/devbox/install-hugin-poc-firewall.sh       # once; --uninstall is the back-out
scripts/supabase-up.sh                                      # start the stack
scripts/check-supabase-offline.sh                           # the boundary test
sudo hugin-poc-firewall status                              # the rules and their counters
journalctl -k | grep HUGIN-POC                              # every attempt to cross the cut
```

- `hugin-poc-firewall` + `hugin-poc-firewall.service` — chain `HUGIN-POC`, entered from `DOCKER-USER` for the bridge `br-hugin-poc`. Forwarded out of the bridge to another network: logged, rejected with `icmp-net-unreachable` (what a container sees with the network off). Forwarded into the bridge: logged, dropped. Host processes reach the published ports through docker-proxy, outside `FORWARD`. The unit waits for Docker's `DOCKER-USER` (F-030), is restarted with Docker (`PartOf=`), and has no `ExecStop`: stopping it leaves the rules. Shares no file or chain with F-029's `docker-lan-guard`.
- `install-hugin-poc-firewall.sh` — script to `/usr/local/sbin/`, unit to `/etc/systemd/system/`, enabled and started, restarted once to show the rules do not pile up.
- `supabase-jail` + `supabase-jail.conf` — the CLI's network jail: the same network walls as the app's, but no read-only file system, and Docker's socket, the one daemon socket bound back, gives it root's rights on the host. The CLI connects to the stack itself during a start (database 54622, API 54621); each of the two ports gets a `socat` bridge through a unix socket. `scripts/supabase-up.sh` runs `start` in it every time, and then sets `restart=no` on every container: after a reboot the stack stays down until it is started again, behind the cut and the checks.
- The stack's network (`supabase_network_hugin_poc`, made by `supabase-up.sh`): bridge name `br-hugin-poc` (what the rules match), no masquerade, `host_binding_ipv4=127.0.0.1` (ports on loopback). Every container gets `--dns 192.0.2.53` from `tools/supabase/docker-shim/`: with the host's resolver on `127.0.0.53`, Docker's embedded resolver would otherwise forward lookups from the host's namespace, past the cut.

## The graph store, Neo4j (package 1.3a)

Neo4j 5.26 LTS Community holds the case model (user decision 2026-10-26). It runs in one container, `hugin_poc_neo4j`, on the Supabase stack's network, so the same firewall rule cuts it off: no firewall change, no sudo. Bolt only, on `127.0.0.1:54630`.

```
scripts/neo4j-up.sh                 # start, behind the cut, checked
scripts/neo4j-down.sh               # stop hugin_poc_neo4j, nothing else
scripts/check-neo4j-offline.sh      # the boundary test
scripts/save-neo4j-image.sh         # network on: the image into vendor/images/
```

- `neo4j.env` — the store's settings, passed with `--env-file`: HTTP and HTTPS off, the usage report, the client analytics flag and Bolt telemetry off, heap 512m, page cache 128m, transaction memory capped, the query log, its parameter logging and the transaction log off (read back at each start). Strict validation stops the start on a misspelt name. Never a plugin or an extension script: the entrypoint would download the one and source the other.
- `scripts/neo4j-up.sh` — refuses without `hugin-poc-firewall.service`, makes or checks the network (`scripts/lib/hugin-poc-network.sh`, shared with `supabase-up.sh`), runs the image by its id and never pulls (it loads `vendor/images/` after its checksum if the image is missing), makes `NEO4J_PASSWORD` in `app/backend/.env` at the first start and writes the container's auth file at each, starts the container read-only as the host user with no capabilities, then checks it as `supabase-up.sh` checks the stack (one network, DNS `192.0.2.53`, ports on loopback, `restart=no`) and logs in to compare the server's settings. A failed check stops it.
- The container never restarts by itself: after a reboot, run `scripts/neo4j-up.sh` again.
- The store and the Supabase containers share the bridge, so they can reach each other; the cut only stops what leaves or enters the bridge.

## The embedders on the router (retrieval step 2)

The embedder's two presets (same GGUF, `device = none` on the CPU one; their names are the `served_name` of the placements `cpu` and `gpu` in `config/embedders.toml`) are sections of the router's `models.ini` in the model server's repository. The app reaches them over the router socket like the chat models, so the jail's walls and allow-list do not change; `jail.conf` only names the embedder registry with the socket address (`HUGIN_EMBEDDER_REGISTRY_PATH=config/embedders.offline.toml`, retrieval step 4; an overlay of `config/embedders.toml` that replaces only the address). The router runs with `--models-max 1`: a request for an embedder unloads the chat model, and the next chat request loads it again (about 6 s).

```
scripts/check-embed-router.sh            # listed, one call per id, VRAM, cosine, chat back, chat-cut
scripts/check-embed-router.sh --no-cut   # without the test of a running chat call
```

- The script makes every request from `hugin-jail`, over `/run/hugin/model/router.sock`; `nvidia-smi` runs on the host between calls. Results go to `var/check-embed-router/<UTC time>/`, written on the host only: the directory is a host-side record, read-only in the jail, and the probe prints what it finds, the vectors included (user decision D151). It never edits `models.ini` and never restarts the router, and it leaves the chat model loaded.
- Run it at an agreed time: it evicts the chat model several times and, in the last test, asks for an embedder while a short generation runs. Observed 2026-10-27: the router lets the running generation finish, and the embedder request waits for it (see `.ai/logs/poc/day-2026-10-27/w4-retrieval.md`).

## Node and the explorer's dependencies (2026-11-13)

The explorer's frontend is Angular 22 (user decision D92) on Node 26 LTS (D93) in `/opt/node` (D94); the distribution's Node 18 in `/usr/bin` stays as it is. Two networked steps, run by the user once, in this order:

```
scripts/install-node.sh
scripts/fetch-explorer-deps.sh
```

- `scripts/install-node.sh` — Node 26.13.1, pinned in the script, from the official linux-x64 tarball. As the user, it downloads into a temporary directory and checks: the release keyring against the git blob pinned at a commit of `nodejs/release-keys`; the signature on `SHASUMS256.txt` with `gpgv` and that keyring alone; the signer against the releasers' keys pinned in the script; the tarball's SHA-256 against the signed list and the pin. Only then does one `sudo` call write under `/opt`: `/opt/node-v26.13.1-linux-x64/`, owned by root and writable by root only, the SHA-256 list of its files next to it (`.sha256`), and the symlink `/opt/node`. Nothing else changes: no apt package, no `PATH`, no shell profile. `/opt` is outside `$HOME`, which the jail hides, and a jailed process cannot write to it. Run again, it only verifies. `--from DIR` checks the four files from a directory instead of downloading them. An older version stays in `/opt`, and the script prints how to remove it. To remove this one: `sudo rm -rf /opt/node-v26.13.1-linux-x64 /opt/node`, then `sudo rm -f` its `.sha256`.
- `scripts/fetch-explorer-deps.sh` — `fastapi` and `uvicorn` into `app/backend` through Poetry (`pyproject.toml`, `poetry.lock`, the dev venv), and the wheel set rebuilt by `scripts/build-offline-set.sh`; then `app/frontend/` from `ng new` of a pinned `@angular/cli` 22, its `package-lock.json`, and npm's cache in `vendor/npm-cache/` (gitignored), checked by an `npm ci --offline`. `--python` or `--frontend` runs one part. It refuses to overwrite an existing `app/frontend/`.
- From then on nothing needs the network. `scripts/fe` runs the frontend's commands (`scripts/fe npm test`, `scripts/fe npm run build`) in `app/frontend/` with `/opt/node/bin` first on `PATH` and npm offline; `scripts/offline-install-frontend.sh` reinstalls `node_modules` from the cache with `npm ci --offline`.
