# Variant B: one model server inside the hospital network

**Design note. Not built. Nothing in this repository implements it.**

This note sketches how the demonstrator's controls would carry over to a central GPU server inside a hospital network. It is a preliminary view, not a design. Nobody has made a build estimate, so this note gives none.

## Where it stands

The project's development rules, which are not published, describe a second topology: one server, with thin clients on the LAN. It is described and not built. On 2026-11-15 the author cut topologies 2 and 3 from the PoC minimum (D141 in [decisions.md](decisions.md)). For the PoC, the claim that the jailed app, the jailed model router and the stores send no case data to another host holds for topology 1 only ([threat-model.md](threat-model.md)). Login, roles and multiple users are outside the PoC. An earlier, unpublished architecture note by the author places the system on the data owner's hardware, so that raw data does not leave it. Variant B fits that aim. The note predates the PoC and names a model and a vector store that the PoC does not use.

## The changed claim

The claim changes from "the jailed app, the jailed model router and the stores send no case data to another host" to this: "case data moves only between the hospital's workstations and one server inside the hospital network, and that server sends it nowhere else". The workstation becomes an interface with a browser. The boundary to defend becomes a network and a group of people, not one account.

```mermaid
flowchart LR
    subgraph HN["Hospital network"]
        WS["workstations<br/>browser under hospital policy"]
        IDP["identity provider"]
        LOG["central logging"]
        BK[("backup target")]
        ADM["central IT admins"]
        subgraph SRV["GPU server"]
            RP["reverse proxy<br/>TLS, login"]
            subgraph JA["app jail"]
                APP["hugin app"]
                CL[("call log")]
            end
            subgraph MJ["model jail"]
                LLM["model server, GPU"]
            end
            subgraph ST["store bridge, cut"]
                DB[("case store, retrieval store")]
            end
        end
    end
    UPD["release bundle<br/>(offline media)"]
    NET["Internet"]
    WS -->|"TLS"| RP --> APP
    RP -->|"authentication"| IDP
    APP --> LLM
    APP --> DB
    APP --> CL
    SRV -.->|"what may be shipped?"| LOG
    SRV -.->|"encrypted?"| BK
    ADM -.->|"root"| SRV
    UPD -.-> SRV
    SRV -.->|"no route"| NET
```

## What carries over and what changes

| Area | Single machine today | Variant B | Verdict |
|---|---|---|---|
| App and model jails | systemd user units, `PrivateNetwork=yes` | system units on the server; they need `PrivateUsers=` set explicitly (L5) | carries over, with that change |
| Egress guard, allow-list, tracing pins, no telemetry, schemas, provenance checks | `hugin/core/`, `hugin/provider/`, `hugin/ingest/` | unchanged; allow-list entries change by configuration | carries over |
| Store cut, the `hugin_app` role, Neo4j settings | `deploy/devbox/`, `hugin/retrieval/store.py` | add the shared-deployment checklist: a database trigger that refuses schema changes (DDL) by `hugin_app`; the stack's own API signing secret, kept from the app role; random owner passwords and a Postgres client-authentication rule (`pg_hba.conf`) (M1); unused Supabase services switched off | carries over, then hardened |
| Offline install | wheels and the Neo4j image pinned by hash | a signed release bundle and a documented internal update path; the Supabase images and the chat weights in the set | rebuild |
| The way in | a unix socket with mode 0600, no login, one user | TLS on the LAN behind a reverse proxy; login through the hospital's identity provider; authorisation per user and per case; the bind address and the trusted-host list change by configuration (`hugin/api/serve.py`, `hugin/api/app.py`) | rebuild |
| Model server access | a jailed socket for the app; `127.0.0.1:8081` open to local accounts with no key; shared with other local clients on the same machine | reachable from the app's jail only; no other clients; no host bridge; the per-request state endpoint off (`--no-slots`, M2) | rebuild |
| Call log | one user's file, mode 0600 | a central store of every department's case text: access control, a user id per entry, retention and deletion, tamper evidence, encryption at rest | rebuild |
| Case store | Neo4j Community, one database | Community has one database and no roles. Separating departments needs separate instances or checks in the app | new design |
| Secrets | `.env`, mode 0600 | a secrets service behind the existing `SecretSource` protocol (`hugin/core/secrets.py`) | carries over as an interface |
| Canary test | one user, local logs | add cross-user checks (a marker from user A's case never reaches user B), and scans of the proxy's, the identity provider's and the central logs, and of backups | extended |
| Browser | Brave, a throwaway profile, the host's network | hospital browsers with a managed policy: no translation, cloud spelling or extensions on this origin; the content security policy and `no-store` carry over | new control, outside the app |

The verdicts are a reading of the code and configuration, not results. None of them has been tried on a server.

## New threats

- Case text crosses the LAN. This needs TLS and a server certificate that the hospital manages.
- A user reads another department's case. This needs authorisation.
- An administrator with root reads the call log or the stores. This needs separation of duties and logged admin access.
- The server's own agents are outbound paths that the app's controls do not see. Examples are endpoint protection with cloud sample upload, or a monitoring agent.
- Central log shipping can copy case text if a log ever holds it.
- Backups copy the call log.
- The server needs time, name and identity services inside the hospital. These are new allowed paths at host level.
- Several users share one model server, so a prompt, or the server's cache of processed prompt tokens, could be visible across users. Today one model call runs at a time, so users would queue.

## Open design questions

- B1. Which identity provider, and does login happen at the reverse proxy or in the app?
- B2. What is the unit of authorisation: a user, a case, a department, or a review team?
- B3. Who may see the call log without a request: the data protection officer, the admins, both, or neither?
- B4. How long are the call log and the case store kept, and who deletes them?
- B5. Does each department get its own case store instance, or one store with checks in the app?
- B6. Does the hospital's endpoint-protection agent run on the server, and can its sample upload be turned off?
- B7. How do model and app updates arrive: on offline media, or from an internal repository? Who signs them?
- B8. Where do backups go, and are they encrypted with a key the hospital holds?
- B9. Does the model server serve this app alone, or is the GPU shared with other hospital workloads?
- B10. Which central logs may receive what? The proposal is ids and codes only, and never the call log.
