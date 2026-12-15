# Security policy

Hugin Munin is a demonstrator, not a product. It has no releases and no supported versions. Report against the code on the default branch.

## How to report a vulnerability

Use GitHub's private vulnerability reporting on this repository: open the "Security" tab and choose "Report a vulnerability". Please do not open a public issue for a vulnerability. All data in this repository is synthetic; do not put real patient data in a report.

No response time is promised.

## In scope

- **The egress boundary of claim 1** in [README.md](README.md): any way for case data to reach another host from the jailed app, the jailed model router or the two stores, in the single-machine setup. The claim holds for commands started through the jail wrapper, with the firewall unit, a host firewall and the jailed router in place.
- **The citation checker:** a quote that the checker accepts although it differs from the source text at its offsets, or a fact stored without a checked quote.

The named exceptions of claim 1 are out of scope: the browser that shows the case explorer, the development tools, and project code that runs on the host without the jail. Clinical correctness is out of scope too.

## Known open threats

[docs/threat-model.md](docs/threat-model.md) lists 25 threats and says which ones are open. [docs/security.md](docs/security.md) lists the findings of the security review, with their state. A report on a threat listed as open is welcome when it shows a new way to use it.
