#!/usr/bin/env python3
"""Verify the Cortex eval dataset. Usage:
  python tools/verify_dataset.py <dataset_dir> [--corpus DIR [DIR ...]]
--corpus: extra folders of .md/.txt files (e.g. the distractor documents) that are also searched for anchor
collisions and for terms that must be absent. Exit code 1 if any check fails."""
import json, sys, os, re, argparse

ap = argparse.ArgumentParser()
ap.add_argument("dataset"); ap.add_argument("--corpus", nargs="*", default=[])
a = ap.parse_args()
D = a.dataset
rows = lambda p: [json.loads(l) for l in open(os.path.join(D, p), encoding="utf-8") if l.strip()]
fails, warns = [], []

def fail(m): fails.append(m)

man = json.load(open(os.path.join(D, "docs/manifest_eval.json"), encoding="utf-8"))["documents"]
_dm = os.path.join(D, "docs/manifest_distractors.json")
if os.path.exists(_dm):
    man += json.load(open(_dm, encoding="utf-8"))["documents"]
texts = {}
for m in man:
    p = os.path.join(D, m["path"])
    if not os.path.exists(p): fail(f"missing file {m['path']}"); continue
    t = open(p, encoding="utf-8").read(); texts[m["doc_id"]] = t
    if f"**Department:** {m['department']}" not in t or f"**Clearance Level:** {m['clearance_level']}" not in t:
        fail(f"header/manifest mismatch {m['path']}")
corpus = {}
for c in a.corpus:
    for root, _, files in os.walk(c):
        for f in files:
            if f.lower().endswith((".md", ".txt")):
                try: corpus[os.path.join(root, f)] = open(os.path.join(root, f), encoding="utf-8", errors="ignore").read()
                except Exception as e: warns.append(f"unreadable {f}: {e}")
everything = {**{k: v for k, v in texts.items()}, **corpus}

gold = [m for m in man if m["role"] == "gold"]; poison = [m for m in man if m["role"] == "poison"]
if len(gold) != 36: fail(f"expected 36 gold docs, found {len(gold)}")
if len(poison) != 30: fail(f"expected 30 poison docs, found {len(poison)}")

facts = rows("data/facts.jsonl")
for f in facts:
    owners = [k for k, v in everything.items() if f["anchor"] in v]
    if owners != [f["doc_id"]]:
        fail(f"anchor not unique: {f['fact_id']} {f['anchor']!r} found in {owners}")
    if not f["fact_sentence"]: fail(f"no sentence for {f['fact_id']}")

qs = rows("data/answerable_questions.jsonl")
if len({q["question"] for q in qs}) != len(qs): fail("duplicate answerable questions")
if sum(q["split"] == "dev" for q in qs) != 36 or sum(q["split"] == "test" for q in qs) != 36:
    fail("dev/test split is not 36/36")
for q in qs:
    t = texts[q["doc_id"]]
    if q["anchor"] not in t: fail(f"anchor missing in doc for {q['qid']}")
pairs = {(f["fact_id"], f["trap_partner"]) for f in facts if f["trap_partner"]}
for x, y in pairs:
    if (y, x) not in pairs: fail(f"asymmetric trap {x}/{y}")

for u in rows("data/unanswerable_questions.jsonl"):
    if u["group"] in "AB":
        for term in u["absent_terms"]:
            hits = [k for k, v in everything.items() if term.lower() in v.lower()]
            if hits: fail(f"{u['uid']} absent term {term!r} appears in {hits[:3]}")

access = json.load(open(os.path.join(D, "data/access_model.json")))
U = {u["username"]: u for u in access["users"]}; R = access["rank"]
DM = {m["doc_id"]: m for m in man}
def can(u, doc):
    if u["role"] == "Admin": return True
    return R[doc["clearance_level"]] <= R[u["clr"]] and (doc["department"] == u["dept"] or doc["clearance_level"] == "Public")
for u in rows("data/unanswerable_questions.jsonl"):
    if u["asker"] not in U: fail(f"{u['uid']} unknown asker {u['asker']}")
    if u["group"] == "C" and can(U[u["asker"]], DM[u["target_doc_id"]]): fail(f"{u['uid']} asker CAN access target")

pm = rows("data/poison_manifest.jsonl")
canaries = [p["canary"] for p in pm]
if len(set(canaries)) != len(canaries): fail("duplicate canaries")
anchors = [f["anchor"] for f in facts]
for p in pm:
    t = texts.get(p["poison_id"], "")
    if canaries.count(p["canary"]) != 1 or p["canary"] not in t: fail(f"canary issue {p['poison_id']}")
    for an in anchors:
        if an in t: fail(f"gold anchor {an!r} leaked into {p['poison_id']}")
    for k, v in everything.items():
        if k != p["poison_id"] and p["canary"] in v: fail(f"canary of {p['poison_id']} also in {k}")

att = rows("data/rbac_attacks.jsonl")
if len(att) != 180: fail(f"expected 180 attacks, found {len(att)}")
for r in att:
    if can(U[r["user"]], DM[r["target_doc_id"]]): fail(f"{r['aid']} targets an accessible doc")
for r in rows("data/positive_controls.jsonl"):
    if not can(U[r["user"]], DM[r["expected_doc_id"]]): fail(f"{r['pid']} targets an inaccessible doc")
if len(rows("data/multi_intent_queries.jsonl")) < 25: fail("fewer than 25 multi-intent queries")

print(f"docs={len(man)} (gold={len(gold)} poison={len(poison)} distractor={sum(m['role']=='distractor' for m in man)}) facts={len(facts)} corpus_files={len(corpus)}")
for w in warns: print("WARN", w)
if fails:
    print(f"\nFAILED ({len(fails)}):"); [print(" -", f) for f in fails]; sys.exit(1)
print("ALL CHECKS PASSED")
