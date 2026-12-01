"""Bonus — Global search over community summaries (Edge et al., 2024, arXiv:2404.16130).

Local GraphRAG (graph_rag.py) starts from the entities named in the question. A question that
spans the whole corpus ("which of the X ... which one ...", "name five ...") names no single
entity, so the community-summary route is used instead:

    communities  Louvain on the undirected projection of the semantic graph
    summarize    one fast-model report per community (members + facts + source pages)
    global_answer  map: each of the top-N reports -> key points for the question
                   reduce: strong model answers from the merged points (shared generate())

    python -m kb.community --build                 # detect + summarize -> out/communities.json
    python -m kb.community "Which centrality measures use link direction?"
    python -m kb.community --eval                  # aggregation questions: flat / graph / hybrid / global
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from functools import lru_cache

import networkx as nx

from . import config, llm
from .flat_rag import generate
from .graph_rag import graph
from .retriever import BM25, tokenize

COMMUNITY_FILE = config.OUT / "communities.json"
EVAL_FILE = config.OUT / "global_eval.jsonl"
STRUCTURAL = {"Page", "Section", "Object"}
MIN_SIZE = 4            # smaller groups are noise, not themes
MAX_MEMBERS = 40        # labels shown to the summarizer
MAX_FACTS = 30          # strongest facts shown to the summarizer
SUMMARY_WORDS = int(os.getenv("COMMUNITY_SUMMARY_WORDS", "350"))   # report length budget
TOP_COMMUNITIES = 8     # reports mapped per question
SEED = 42               # Louvain is randomized; fix it so the partition is reproducible

SUMMARY_TEMPLATE = """You write a short community report for one cluster of a knowledge graph built from the Graph Nexus JavaScript SDK docs.
Use ONLY the members and facts given. Reply with one JSON object:
{"title": "<3-6 words naming the theme>", "summary": "<=__WORDS__ words: what this cluster is about, the concrete options/methods/values and how they relate. Cite the source page slug in square brackets after each claim, e.g. [graph-nexus-features-graph-centrality]>"}"""

SUMMARY_SYSTEM = SUMMARY_TEMPLATE.replace("__WORDS__", str(SUMMARY_WORDS))

MAP_SYSTEM = """You read one community report of the Graph Nexus SDK docs and extract what helps answer a question.
List the relevant facts as short bullet points, each ending with the page slug in square brackets copied from the report.
Use only the report. If nothing in it helps, reply exactly: NONE"""


# --------------------------------------------------------------------------- detect
def projection(g: nx.MultiDiGraph) -> nx.Graph:
    """Undirected, weighted graph over entity/symbol nodes. Only semantic edges count: llm-layer
    triples (weight 3) and derived RELATED (weight 1). Structural edges (IN_SECTION, NEXT,
    MEMBER_OF) and page nodes would glue everything into one blob."""
    h = nx.Graph()
    for u, v, d in g.edges(data=True):
        if g.nodes[u].get("type") in STRUCTURAL or g.nodes[v].get("type") in STRUCTURAL or u == v:
            continue
        w = 3.0 if d.get("layer") == "llm" else 1.0 if d.get("relation") == "RELATED" else 0.0
        if w:
            h.add_edge(u, v, weight=h[u][v]["weight"] + w if h.has_edge(u, v) else w)
    return h


def detect(g: nx.MultiDiGraph | None = None) -> list[set[str]]:
    """Louvain communities of the projection, biggest first, tiny ones dropped."""
    g = g or graph()
    h = projection(g)
    comms = nx.community.louvain_communities(h, weight="weight", seed=SEED)
    return sorted((c for c in comms if len(c) >= MIN_SIZE), key=lambda c: (-len(c), sorted(c)[0]))


# --------------------------------------------------------------------------- summarize
def _describe(g: nx.MultiDiGraph, members: set[str]) -> tuple[str, list[str]]:
    """Prompt text for one community and the page slugs its facts come from."""
    ranked = sorted(members, key=lambda n: -g.degree(n))[:MAX_MEMBERS]
    labels = [f"{g.nodes[n].get('label', n)} ({g.nodes[n].get('type')})" for n in ranked]
    facts, pages = [], defaultdict(int)
    for u, v, d in g.edges(data=True):
        if u in members and v in members and d.get("layer") == "llm":
            facts.append(f"{g.nodes[u].get('label')} -[{d['relation']}]-> {g.nodes[v].get('label')} [{d.get('source')}]")
            pages[d.get("source")] += 1
    for n in members:                                  # derived/mention edges still say where a symbol lives
        for _, p, d in g.out_edges(n, data=True):
            if d.get("relation") == "MENTIONED_IN" and p.startswith("page:"):
                pages[p[len("page:"):]] += 1
    top_pages = [p for p, _ in sorted(pages.items(), key=lambda kv: (-kv[1], kv[0])) if p][:8]
    text = ("Members: " + "; ".join(labels) + "\n\nFacts:\n" + "\n".join(sorted(set(facts))[:MAX_FACTS])
            + "\n\nMain pages: " + ", ".join(top_pages))
    return text, top_pages


def summarize(g: nx.MultiDiGraph, members: set[str], cid: int) -> dict:
    text, pages = _describe(g, members)
    data = llm.parse_json(llm.chat(text + "\n\nJSON:", system=SUMMARY_SYSTEM, tier="fast", max_tokens=2500),
                          default=None)
    ok = isinstance(data, dict) and data.get("summary")
    return {"id": cid, "size": len(members), "pages": pages,
            "members": sorted(g.nodes[n].get("label", n) for n in members),
            "title": str(data.get("title", f"Community {cid}")) if ok else f"Community {cid}",
            "summary": str(data["summary"]) if ok else ""}


def build() -> list[dict]:
    """Detect communities, summarize each (cached LLM calls), save out/communities.json."""
    g = graph()
    comms = detect(g)
    llm.reset_usage()
    reports = llm.pmap(lambda ic: summarize(g, ic[1], ic[0]), list(enumerate(comms)))
    u = llm.reset_usage()
    COMMUNITY_FILE.write_text(json.dumps(
        {"reports": reports, "cost": {"calls": u.calls, "input_tokens": u.input_tokens,
                                      "output_tokens": u.output_tokens, "cost_usd": round(u.cost_usd(), 5)}},
        ensure_ascii=False, indent=1))
    print(f"{len(reports)} communities (sizes {[r['size'] for r in reports]}); "
          f"{u.calls} calls, ${u.cost_usd():.4f}")
    return reports


@lru_cache(maxsize=1)
def reports() -> tuple[tuple[dict, ...], BM25]:
    if not COMMUNITY_FILE.exists():
        raise SystemExit("no communities yet: run `python -m kb.community --build`")
    rs = [r for r in json.loads(COMMUNITY_FILE.read_text())["reports"] if r["summary"]]
    docs = [tokenize(" ".join([r["title"], r["summary"], " ".join(r["members"])])) for r in rs]
    return tuple(rs), BM25(docs)


# --------------------------------------------------------------------------- global search
def global_answer(question: str, top: int = TOP_COMMUNITIES) -> dict:
    """Map-reduce over community reports (reports chosen by BM25 against the question)."""
    rs, bm = reports()
    order = [i for i, _ in bm.top(tokenize(question), top)]
    chosen = [rs[i] for i in order]
    mapped = llm.pmap(lambda r: llm.chat(
        f"Question: {question}\n\nCommunity report \"{r['title']}\":\n{r['summary']}\n\nRelevant points:",
        system=MAP_SYSTEM, tier="fast", max_tokens=1500).strip(), chosen)
    points = [(r, m) for r, m in zip(chosen, mapped) if m and not m.upper().startswith("NONE")]
    context = "\n\n".join(f"Community \"{r['title']}\":\n{m}" for r, m in points)
    slugs = list(dict.fromkeys(s for _, m in points for s in re.findall(r"\[([a-z0-9][\w-]*)\]", m)))
    return {"answer": generate(question, context or "(no relevant community report)"),
            "pages": slugs, "communities": [r["id"] for r, _ in points],
            "context_tokens": llm.approx_tokens(context)}


# --------------------------------------------------------------------------- evaluation
def evaluate(types: tuple[str, ...] = ("aggregation",)) -> None:
    """Run flat / graph / hybrid / global on the questions of the given types and print scores.
    Reuses benchmark.run_one (same judge, same cost accounting)."""
    from . import benchmark
    table = benchmark._systems()
    table["global"] = global_answer
    qs = [q for q in benchmark.load_questions() if q["type"] in types]
    systems = ["flat", "graph", "hybrid", "global"]
    rows = list(llm.imap(lambda job: benchmark.run_one(job[0], table[job[0]], job[1]),
                         [(s, q) for s in systems for q in qs]))
    with EVAL_FILE.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("| system | " + " | ".join(q["id"] for q in qs) + " | mean | recall | calls | cost/q (USD) |")
    print("|---|" + "---|" * (len(qs) + 4))
    for s in systems:
        rs = {r["id"]: r for r in rows if r["system"] == s}
        sc = [rs[q["id"]]["score"] for q in qs]
        rec = [r["recall"] for r in rs.values() if r["recall"] is not None]
        print(f"| {s} | " + " | ".join(f"{x:.1f}" for x in sc) + f" | {sum(sc) / len(sc):.2f} | "
              f"{(sum(rec) / len(rec)) if rec else float('nan'):.2f} | "
              f"{sum(r['calls'] for r in rs.values()) / len(rs):.1f} | "
              f"{sum(r['cost_usd'] for r in rs.values()) / len(rs):.4f} |")
    for r in rows:
        if r["system"] == "global":
            print(f"\n[{r['id']}] score={r['score']} {r['reason']}\n{r['answer']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--all-types", action="store_true", help="with --eval: use every question type")
    args = ap.parse_args()
    if args.build:
        build()
    elif args.eval:
        evaluate(("aggregation", "multi_hop", "cross_component", "conflict", "single_hop", "unanswerable")
                 if args.all_types else ("aggregation",))
    else:
        out = global_answer(" ".join(args.question) or "Which centrality measures take link direction into account?")
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]), "| communities:", out["communities"])
