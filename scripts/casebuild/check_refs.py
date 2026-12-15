"""Check every reference of a case's key, skeleton, writing plan and manifest.

    scripts/casebuild/run check_refs case-01 [--research DIR]

Clause ids against testdata/procedures (package 1.2: every key reference resolves to an
existing clause); doc_type, role, gap_type and question refs against the app's vocabulary;
events, cast, facts, sources, halves and placeholders between the key files; the manifest
as a CaseManifest; D13. With the research notes (--research, else the folder named by HUGIN_NOTES_DIR; read only) it also
checks def.* ids against style sheet 4.4 and the procedures' topic and norm refs; without
them (neither given) those checks are skipped and say so. Moved on 2026-10-27 (step 4f) from
04a-case1-tools/check_refs.py (and the front-matter part of procs.py). Since step C6a
(2026-11-14) it also resolves a trap's "seems_to_break" clauses and "facts", and takes a
writing plan with one half (one writer) as well as with two.
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import caselib
import paths
import yaml
from procs import all_clauses, parse

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("case", help="case id (case-01) or case directory")
ap.add_argument("--research", type=Path, help=f"research notes (read only; default: ${paths.NOTES_ENV})")
args = ap.parse_args()
CASE = paths.case_dir(args.case)
research = paths.research_dir(args.research)
load = caselib.load_yaml
key = load(CASE / "key/key.yaml")
sk = load(CASE / "key/skeleton.yaml")
wp = load(CASE / "key/writing-plan.yaml")
gt = load(CASE / "key/grid-tables.yaml")
man = load(CASE / "manifest.yaml")
voc = load(paths.VOCABULARIES)
def_ids = None
if research is not None:
    style = (research / "_evidence3/D-D-style-sheet.md").read_text(encoding="utf-8")
    cat = style[style.index("### 4.4 Defect catalogue"):style.index("### 4.5")]
    def_ids = set(re.findall(r"^\| (def\.[a-z_]+) \|", cat, re.M))

clauses = all_clauses(paths.PROCEDURES)
doc_types = {i["id"] for i in voc["doc_type"]["items"]}
roles = {i["id"] for i in voc["role_id"]["items"]} | {a for i in voc["role_id"]["items"] for a in i.get("aliases") or []}
gap_types = {i["id"] for i in voc["gap_type"]["items"]}
questions = {i["id"] for i in voc["brief1_question"]["items"]} | {i["id"] for i in voc["checklist_item"]["items"]}
KINDS = {"triage", "admission", "observation", "result", "order", "administration", "procedure", "anaesthesia",
         "consultation", "transfer", "handover", "deterioration_sign", "escalation_call", "resuscitation",
         "limitation_of_treatment", "death", "communication_with_family", "documentation_act",
         "patient_attribute", "diagnosis", "complication", "other"}
DROLES = {"przyczyna_bezposrednia", "przyczyna_wtorna", "przyczyna_wyjsciowa", "rozpoznanie_kliniczne",
          "rozpoznanie_anatomopatologiczne"}

problems = []
def need(cond, msg):
    if not cond:
        problems.append(msg)

events = {e["id"] for e in sk["events"]}
cast = {c["id"] for c in sk["cast"]}
src_ids = {s["source_id"] for s in man["sources"]}
facts = {f["id"] for f in key["facts"]}
devs = {d["id"] for d in key["deviations"]}
dfts = {d["id"] for d in key["defects"]}
tds = {t["id"] for t in key["time_disagreements"]}
traps = {t["id"] for t in key["traps"]}
oks = {o["id"] for o in key["outside_knowledge"]}
key_ids = devs | dfts | tds | traps | oks

# 1. clause references
clause_refs = []
for d in key["deviations"]:
    clause_refs.append((d["id"], d["clause_id"]))
    clause_refs += [(d["id"] + " also", c) for c in d.get("also_acceptable") or []]
for f in key["facts"]:
    clause_refs += [(f["id"], c) for c in f.get("clause_refs") or []]
for d in key["defects"]:
    if d.get("clause_ref"):
        clause_refs.append((d["id"], d["clause_ref"]))
for t in key["time_disagreements"]:
    if t.get("clause_ref"):
        clause_refs.append((t["id"], t["clause_ref"]))
for a in key["acceptable_extra"]:
    clause_refs.append(("acceptable_extra", a["clause_id"]))
for t in key["traps"]:  # a trap may name the clauses it seems to break (case 6, step C6a)
    clause_refs += [(t["id"] + " seems", c) for c in t.get("seems_to_break") or []]
for who, c in clause_refs:
    need(c in clauses, f"{who}: clause {c} does not exist")

# 2. defect ids in the catalogue (style sheet 4.4, in the research notes)
if def_ids is not None:
    for d in key["defects"]:
        need(d["def_id"] in def_ids, f"{d['id']}: {d['def_id']} not in style sheet 4.4")
    for r in key["defect_rates"]:
        if r["def_id"].startswith("def."):
            need(r["def_id"] in def_ids, f"defect_rates: {r['def_id']} not in 4.4")
for t in key["traps"]:
    if t.get("def_id") and def_ids is not None:
        need(t["def_id"] in def_ids, f"{t['id']}: {t['def_id']} not in style sheet 4.4")
    for fa in t.get("facts") or []:
        need(fa in facts, f"{t['id']}: fact {fa}")
planted = Counter(d["def_id"] for d in key["defects"])
for r in key["defect_rates"]:
    if r["def_id"].startswith("def."):
        need(planted.get(r["def_id"], 0) == r["planted"], f"defect_rates {r['def_id']}: planted {r['planted']} but {planted.get(r['def_id'], 0)} defects")
listed = {r["def_id"] for r in key["defect_rates"]}
for d in planted:
    need(d in listed, f"{d} planted but not in defect_rates")

# 3. doc types
for s in man["sources"]:
    need(s["doc_type"] in doc_types, f"manifest {s['source_id']}: doc_type {s['doc_type']}")
for s in wp["sources"]:
    need(s["doc_type"] in doc_types, f"writing plan {s['id']}: doc_type {s['doc_type']}")

# 4. roles
for c in sk["cast"]:
    for r in [c.get("role_id")] + (c.get("also") or []):
        if r:
            need(r in roles, f"cast {c['id']}: role {r}")
for o in key["outside_knowledge"]:
    for r in o["known_by"]:
        need(r in roles, f"{o['id']}: role {r}")

# 5. gap types and question refs (D8: every outside-knowledge item has one)
for o in key["outside_knowledge"]:
    need(o.get("gap_type") in gap_types, f"{o['id']}: gap_type {o.get('gap_type')}")
    need(o.get("question_ref") in questions, f"{o['id']}: question_ref {o.get('question_ref')}")
for f in key["facts"]:
    for q in f.get("question_refs") or []:
        need(q in questions, f"{f['id']}: question_ref {q}")
for a in key["checklist_answers"]:
    need(a["id"] in questions and a["item"] in questions, f"checklist_answers {a['id']}/{a['item']}")

# 6. events, sources, cast, facts referenced
def srcs(lst, who):
    for s in lst:
        need(s in src_ids, f"{who}: source {s}")
for f in key["facts"]:
    need(f["kind"] in KINDS, f"{f['id']}: kind {f['kind']}")
    if f["kind"] == "diagnosis":
        need(f.get("diagnosis_role") in DROLES, f"{f['id']}: diagnosis_role")
    if f["kind"] == "patient_attribute":
        need(f.get("attribute") in ("age", "sex"), f"{f['id']}: attribute")
    for e in f["event_ids"]:
        need(e in events, f"{f['id']}: event {e}")
    srcs(f["sources"], f["id"])
    for l in f.get("links") or []:
        need(l["fact"] in facts, f"{f['id']}: link {l['fact']}")
for d in key["deviations"]:
    for e in d["event_ids"]:
        need(e in events, f"{d['id']}: event {e}")
    srcs(d["sources"], d["id"])
    for fa in d["evidence"].get("facts") or []:
        need(fa in facts, f"{d['id']}: fact {fa}")
    for ob in d["evidence"].get("observations") or []:
        need(ob["source"] in src_ids, f"{d['id']}: observation source {ob['source']}")
    for x in d.get("related_defects") or []:
        need(x in dfts, f"{d['id']}: defect {x}")
for d in key["defects"]:
    need(d["source"] in src_ids, f"{d['id']}: source {d['source']}")
    for e in d["event_ids"]:
        need(e in events, f"{d['id']}: event {e}")
for t in key["time_disagreements"]:
    for e in t["event_ids"]:
        need(e in events, f"{t['id']}: event {e}")
    for r in t["readings"]:
        need(r["source"] in src_ids or r["source"].startswith("all"), f"{t['id']}: source {r['source']}")
for o in key["outside_knowledge"]:
    for e in o["event_ids"]:
        need(e in events, f"{o['id']}: event {e}")
    for p in o["persons"]:
        need(p in cast, f"{o['id']}: person {p}")
    srcs(o["partly_in_sources"], o["id"])
for e in sk["events"]:
    for a in e["actors"]:
        need(a in cast, f"{e['id']}: actor {a}")
    for r in e["recorded_in"]:
        need(r["source"] in src_ids or r["source"] == "all_printouts", f"{e['id']}: source {r['source']}")
    for x in (e.get("planted") or []) + (e.get("outside_knowledge") or []):
        need(x in key_ids, f"{e['id']}: planted/outside id {x} not in key")
    need(e["segment"] in {s["id"] for s in sk["segments"]} | {"none"}, f"{e['id']}: segment")

# 7. writing plan against the manifest; halves (B1 and B2, or one half when one writer
# writes the whole case, as case 6's "B")
wp_ids = [s["id"] for s in wp["sources"]]
halves = {name: set(h["files"]) for name, h in wp["halves"].items()}
in_halves = [f for files in halves.values() for f in files]
overlap = {f for f in in_halves if in_halves.count(f) > 1}
need(not overlap, f"files in more than one half: {overlap}")
need(set(in_halves) == src_ids, "halves do not cover exactly the manifest's sources")
need(set(wp_ids) == src_ids and len(wp_ids) == len(src_ids), "writing plan sources differ from the manifest")
mby = {s["source_id"]: s for s in man["sources"]}
for s in wp["sources"]:
    m = mby[s["id"]]
    need(s["half"] in halves and s["id"] in halves[s["half"]], f"{s['id']}: half")
    for f in ("doc_type", "source_kind"):
        need(s[f] == m[f], f"{s['id']}: {f} plan {s[f]} manifest {m[f]}")
    need(s["file"] == m["file"], f"{s['id']}: file")
    need(s.get("rendering") == m.get("rendering"), f"{s['id']}: rendering")
    need(s["origin_medium"] == m["origin_medium"], f"{s['id']}: origin_medium")
    for a in s.get("authors") or []:
        need(a in cast, f"{s['id']}: author {a}")
    for e in s.get("events") or []:
        need(e in events, f"{s['id']}: event {e}")
    for grp in (s.get("carries") or {}).values():
        if isinstance(grp, list):
            for x in grp:
                need(x in key_ids | facts, f"{s['id']}: carries {x}")

# 8. placeholders
declared = set(man["canary_placeholders"])
used = set()
PH = re.compile(r"\$\{([a-z_][a-z0-9_]*)\}")
for s in wp["sources"]:
    pl = set(s["placeholders"])
    need(pl <= declared, f"{s['id']}: undeclared placeholders {pl - declared}")
    used |= pl
    text = yaml.safe_dump(s, allow_unicode=True)
    for name in PH.findall(text):
        need(name in pl, f"{s['id']}: ${{{name}}} in its plan but not in its placeholder list")
need(used == declared, f"declared but used by no file: {declared - used}")
gtext = yaml.safe_dump(gt, allow_unicode=True)
for name in PH.findall(gtext):
    need(name in declared, f"grid-tables: undeclared ${{{name}}}")
for c in sk["cast"]:
    for p in c.get("placeholders") or []:
        need(p in declared, f"cast {c['id']}: placeholder {p}")

# 9. the manifest validates
from hugin.case.manifest import CaseManifest

CaseManifest.model_validate(man)

# 10. D13: no admission, transfer or death time of the key in the manifest
mtext = (CASE / "manifest.yaml").read_text(encoding="utf-8")
for t in sorted(caselib.manifest_times(mtext) & caselib.d13_times(key)):
    need(False, f"manifest holds the time {t}")

# 11. procedure front matter: topics and norms of the research notes, roles of the vocabulary
if research is not None:
    topics = {t["id"] for t in yaml.safe_load((research / "extract/procedure-topics.yaml").read_text(encoding="utf-8"))["topics"]}
    norms = set(re.findall(r"\bid: (norm\.[\w.-]+)", (research / "extract/norms.yaml").read_text(encoding="utf-8")))
    for p in sorted(paths.PROCEDURES.glob("ST-*.md")):
        fm, _ = parse(p)
        need(all(x in topics for x in fm["topic_refs"]), f"{p.name}: unknown topic_refs")
        need(all(x in norms for x in fm["norm_refs"]), f"{p.name}: unknown norm_refs")
        need(all(r in roles for r in (fm["approved_by_role"], fm["owner_role"])), f"{p.name}: unknown role")

print("procedure clauses:", len(clauses), "in", len({c.split('.')[0] for c in clauses}), "procedures")
print("clause references checked:", len(clause_refs), "distinct:", len({c for _, c in clause_refs}))
print("def.* ids in the style sheet catalogue:", len(def_ids) if def_ids is not None else "skipped (no research notes)", "| defects:", len(dfts), "distinct ids:", len(planted))
print("procedure front matter:", "checked" if research is not None else "skipped (no research notes)")
print("doc_type checks:", len(man["sources"]) + len(wp["sources"]), "| facts:", len(facts), "| deviations:", len(devs),
      "| time disagreements:", len(tds), "| outside knowledge:", len(oks), "| events:", len(events))
print("halves:", ", ".join(f"{name} {len(files)} files" for name, files in halves.items()) + ", overlap", len(overlap))
print("placeholders: declared", len(declared), "used by the plan", len(used))
print("CaseManifest: valid")
print("PROBLEMS:", len(problems))
for p in problems:
    print("  -", p)
sys.exit(1 if problems else 0)
