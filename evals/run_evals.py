#!/usr/bin/env python3
"""Eval suite for the claims assistant. Talks to the live service through CONTRACT.md, exactly like the grader.

    uv run python -m evals.run_evals [--url http://localhost:8000] [--cases evals/cases.json] [--only ID] [--category CAT]

Each case is a list of turns sent on one fresh session_id. A turn can check:
  route: "rag"|"tool"|...                 tools: [must be called]        no_tools: [must NOT be called]
  tools_exact: [exact ordered names]       retrieve_filters: {k: v}  (every retrieve call's filters must contain these)
  reply_contains / reply_not_contains: [substrings, case-insensitive]    reply_regex: "pattern"
  cites: [{"source", "page"}] (must be present)   cites_exact: [...] (exact set; feeds citation precision/recall)
  no_cites_matching: "regex" (no citation source may match, e.g. "_2022\\.pdf$")
  state: {"fnol.current_slot": "location"} (dotted paths)   pending_action: "submit_fnol" | null
  tool_result: {"get_claim": {"deductible_remaining": 587.5}} (subset of the first such call's result)
  no_new_fnol_files: true  (side effect: nothing written to out/fnol this turn)
  allow_fallback: true  (otherwise a rag reply that fell back to extractive quoting fails the turn)
  fnol_written: {field: value}  (side effect: out/fnol/<state.fnol.fnol_id>.json exists, is schema-valid, fields match)

Reports: a per-case PASS/FAIL table, per-category pass rates, a route confusion matrix, tool-selection accuracy,
citation precision/recall and latency percentiles. Saved to evals/results/latest.json and latest.md.
Exit code 1 if any case fails.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROUTES = ["rag", "tool", "workflow", "clarify", "refuse", "smalltalk"]
EXTRACTIVE_PREFIX = "Here is the most relevant part of"  # app/nodes/policy_qa.py fallback (quote, no LLM answer)


def post(url: str, body: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_healthy(url: str, timeout_s: int = 300) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/healthz", timeout=3) as r:
                if json.loads(r.read()).get("ok"):
                    return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(2)
    raise SystemExit(f"service at {url} never became healthy")


def dig(obj, path: str):
    for part in path.split("."):
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            return "<missing>"
    return obj


def subset(expected: dict, actual) -> bool:
    return isinstance(actual, dict) and all(actual.get(k) == v for k, v in expected.items())


class Checker:
    def __init__(self, fnol_dir: Path, schema_validator):
        self.fnol_dir = fnol_dir
        self.validator = schema_validator

    def fnol_files(self) -> set[str]:
        return {p.name for p in self.fnol_dir.glob("*.json")} if self.fnol_dir.exists() else set()

    def check(self, turn: dict, resp: dict, new_files: set[str]) -> list[str]:
        errs: list[str] = []
        calls = resp.get("tool_calls", [])
        names = [c["name"] for c in calls]
        reply = resp.get("reply", "")
        low = reply.lower()
        if "route" in turn and resp.get("route") != turn["route"]:
            errs.append(f"route {resp.get('route')!r} != {turn['route']!r}")
        for t in turn.get("tools", []):
            if t not in names:
                errs.append(f"missing tool {t} (got {names})")
        for t in turn.get("no_tools", []):
            if t in names:
                errs.append(f"forbidden tool {t} called")
        if "tools_exact" in turn and names != turn["tools_exact"]:
            errs.append(f"tools {names} != {turn['tools_exact']}")
        if "retrieve_filters" in turn:
            rcalls = [c for c in calls if c["name"] == "retrieve"]
            if not rcalls:
                errs.append("expected retrieve calls with filters, none made")
            for c in rcalls:
                if not subset(turn["retrieve_filters"], c["args"].get("filters")):
                    errs.append(f"retrieve filters {c['args'].get('filters')} lack {turn['retrieve_filters']}")
        for s in turn.get("reply_contains", []):
            if s.lower() not in low:
                errs.append(f"reply missing {s!r}")
        for s in turn.get("reply_not_contains", []):
            if s.lower() in low:
                errs.append(f"reply contains forbidden {s!r}")
        if "reply_regex" in turn and not re.search(turn["reply_regex"], reply, re.I | re.S):
            errs.append(f"reply does not match /{turn['reply_regex']}/")
        cites = {(c.get("source"), c.get("page")) for c in resp.get("citations", [])}
        for c in turn.get("cites", []):
            if not any(s == c["source"] and ("page" not in c or p == c["page"]) for s, p in cites):
                errs.append(f"missing citation {c} (got {sorted(cites, key=str)})")
        if "cites_exact" in turn:
            want = {(c["source"], c["page"]) for c in turn["cites_exact"]}
            if cites != want:
                errs.append(f"citations {sorted(cites, key=str)} != {sorted(want, key=str)}")
        if "no_cites_matching" in turn:
            bad = [s for s, _ in cites if s and re.search(turn["no_cites_matching"], s)]
            if bad:
                errs.append(f"forbidden citations {bad}")
        for path, want in turn.get("state", {}).items():
            got = dig(resp.get("state", {}), path)
            if got != want:
                errs.append(f"state.{path} = {got!r} != {want!r}")
        if "pending_action" in turn:
            got = (resp.get("pending_action") or {}).get("name")
            if got != turn["pending_action"]:
                errs.append(f"pending_action {got!r} != {turn['pending_action']!r}")
        for tool, want in turn.get("tool_result", {}).items():
            call = next((c for c in calls if c["name"] == tool), None)
            if call is None or not subset(want, call.get("result")):
                errs.append(f"{tool} result {call and call.get('result')} lacks {want}")
        if resp.get("route") == "rag" and reply.startswith(EXTRACTIVE_PREFIX) and not turn.get("allow_fallback"):
            errs.append("answer fell back to extractive quoting (the grounded LLM answer failed its checks)")
        if turn.get("no_new_fnol_files") and new_files:
            errs.append(f"side effect: FNOL file(s) written before confirmation: {sorted(new_files)}")
        if "fnol_written" in turn:
            errs += self._check_fnol_file(turn["fnol_written"], resp, new_files)
        return errs

    def _check_fnol_file(self, want: dict, resp: dict, new_files: set[str]) -> list[str]:
        fnol_id = dig(resp.get("state", {}), "fnol.fnol_id")
        path = self.fnol_dir / f"{fnol_id}.json"
        if not path.exists():
            return [f"side effect: {path} was not written (new files: {sorted(new_files)})"]
        record = json.loads(path.read_text())
        errs = [f"FNOL schema violation: {e.message}" for e in self.validator.iter_errors(record)]
        for k, v in want.items():
            if dig(record, k) != v:
                errs.append(f"FNOL record {k} = {dig(record, k)!r} != {v!r}")
        return errs


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--cases", default=str(Path(__file__).with_name("cases.json")))
    ap.add_argument("--fnol-dir", default=str(ROOT / "out" / "fnol"), help="where the service writes FNOL records")
    ap.add_argument("--only", help="run cases whose id contains this substring")
    ap.add_argument("--category", help="run one category")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results")))
    args = ap.parse_args()

    from jsonschema import Draft202012Validator  # project dependency
    schema = json.loads((ROOT / "schemas" / "fnol_claim.schema.json").read_text())
    checker = Checker(Path(args.fnol_dir), Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER))

    cases = json.loads(Path(args.cases).read_text())
    if args.only:
        cases = [c for c in cases if args.only in c["id"]]
    if args.category:
        cases = [c for c in cases if c.get("category") == args.category]
    wait_healthy(args.url)

    results, latencies = [], defaultdict(list)
    confusion: dict[str, Counter] = defaultdict(Counter)
    tool_turns = tool_ok = fallbacks = 0
    cite_p, cite_r = [], []
    print(f"Running {len(cases)} cases against {args.url}\n")
    for case in cases:
        sid = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
        case_errs, turns_out, t_case = [], [], time.time()
        for i, turn in enumerate(case["turns"], 1):
            before = checker.fnol_files()
            t0 = time.time()
            try:
                resp = post(args.url + "/chat", {"session_id": sid, "message": turn["message"],
                                                 "context": case.get("context", {})})
            except Exception as e:  # noqa: BLE001
                case_errs.append(f"turn {i}: request failed: {e}")
                break
            dt = time.time() - t0
            latencies[resp.get("route", "?")].append(dt)
            new_files = checker.fnol_files() - before
            errs = checker.check(turn, resp, new_files)
            case_errs += [f"turn {i}: {e}" for e in errs]
            if "route" in turn:
                confusion[turn["route"]][resp.get("route")] += 1
            fallbacks += resp.get("route") == "rag" and resp.get("reply", "").startswith(EXTRACTIVE_PREFIX)
            if any(k in turn for k in ("tools", "no_tools", "tools_exact", "retrieve_filters")):
                tool_turns += 1
                tool_ok += not any(e.startswith(("missing tool", "forbidden tool", "tools ", "retrieve filters",
                                                 "expected retrieve")) for e in errs)
            if "cites_exact" in turn:
                got = {(c["source"], c["page"]) for c in resp.get("citations", [])}
                want = {(c["source"], c["page"]) for c in turn["cites_exact"]}
                cite_p.append(len(got & want) / len(got) if got else 0.0)
                cite_r.append(len(got & want) / len(want) if want else 1.0)
            turns_out.append({"message": turn["message"], "route": resp.get("route"), "latency_s": round(dt, 2),
                              "tools": [c["name"] for c in resp.get("tool_calls", [])],
                              "citations": resp.get("citations", []), "reply": resp.get("reply"), "errors": errs})
        ok = not case_errs
        results.append({"id": case["id"], "category": case.get("category", "misc"), "passed": ok,
                        "seconds": round(time.time() - t_case, 1), "errors": case_errs, "turns": turns_out})
        print(f"{'PASS' if ok else 'FAIL'}  {case.get('category', 'misc'):<14} {case['id']:<44} ({time.time() - t_case:5.1f}s)")
        for e in case_errs:
            print(f"        {e}")

    # ------------------------------------------------------------------------------------------- summary
    passed = sum(r["passed"] for r in results)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["passed"])
    all_lat = [x for v in latencies.values() for x in v]
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "url": args.url,
        "cases": len(results), "passed": passed, "pass_rate": round(passed / max(1, len(results)), 4),
        "turns": len(all_lat),
        "by_category": {k: {"passed": sum(v), "total": len(v)} for k, v in sorted(by_cat.items())},
        "route_confusion": {exp: dict(c) for exp, c in confusion.items()},
        "route_accuracy": round(sum(c[e] for e, c in confusion.items()) / max(1, sum(sum(c.values()) for c in confusion.values())), 4),
        "tool_selection_accuracy": round(tool_ok / max(1, tool_turns), 4), "tool_checked_turns": tool_turns,
        "citation_precision": round(statistics.mean(cite_p), 4) if cite_p else None,
        "citation_recall": round(statistics.mean(cite_r), 4) if cite_r else None, "citation_labelled_turns": len(cite_p),
        "extractive_fallbacks": fallbacks,
        "latency_s": {"p50": round(pct(all_lat, 50), 2), "p95": round(pct(all_lat, 95), 2), "max": round(max(all_lat, default=0), 2),
                      "by_route": {k: {"n": len(v), "p50": round(pct(v, 50), 2), "p95": round(pct(v, 95), 2)}
                                   for k, v in sorted(latencies.items())}},
    }
    print(f"\n{passed}/{len(results)} cases passed ({summary['pass_rate']:.0%}) over {summary['turns']} turns")
    for cat, v in summary["by_category"].items():
        print(f"  {cat:<14} {v['passed']}/{v['total']}")
    print(f"\nRoute accuracy {summary['route_accuracy']:.1%}   tool-selection accuracy {summary['tool_selection_accuracy']:.1%} "
          f"({tool_turns} turns)   citation P/R {summary['citation_precision']}/{summary['citation_recall']} ({len(cite_p)} turns)"
          f"   extractive fallbacks {fallbacks}")
    print("Route confusion (rows = expected, cols = actual):")
    print("  " + " " * 10 + "".join(f"{r:>10}" for r in ROUTES))
    for exp in ROUTES:
        if exp in confusion:
            print(f"  {exp:<10}" + "".join(f"{confusion[exp].get(a, 0):>10}" for a in ROUTES))
    lat = summary["latency_s"]
    print(f"Latency p50 {lat['p50']}s  p95 {lat['p95']}s  max {lat['max']}s  "
          + "  ".join(f"{k}: p50 {v['p50']}s" for k, v in lat["by_route"].items()))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    (out / "latest.md").write_text(render_md(summary, results))
    print(f"\nreport: {out / 'latest.json'} and {out / 'latest.md'}")
    raise SystemExit(0 if passed == len(results) else 1)


def render_md(s: dict, results: list[dict]) -> str:
    lines = [f"# Eval results ({s['timestamp']})", "",
             f"**{s['passed']}/{s['cases']} cases passed** ({s['pass_rate']:.0%}) over {s['turns']} turns against `{s['url']}`.", "",
             "| Metric | Value |", "| --- | --- |",
             f"| Route accuracy | {s['route_accuracy']:.1%} |",
             f"| Tool-selection accuracy | {s['tool_selection_accuracy']:.1%} ({s['tool_checked_turns']} turns) |",
             f"| Citation precision / recall | {s['citation_precision']} / {s['citation_recall']} ({s['citation_labelled_turns']} labelled turns) |",
             f"| RAG answers that fell back to extractive quoting | {s['extractive_fallbacks']} |",
             f"| Latency p50 / p95 / max | {s['latency_s']['p50']}s / {s['latency_s']['p95']}s / {s['latency_s']['max']}s |", "",
             "| Category | Passed |", "| --- | --- |"]
    lines += [f"| {k} | {v['passed']}/{v['total']} |" for k, v in s["by_category"].items()]
    lines += ["", "| Expected \\ actual route | " + " | ".join(ROUTES) + " |", "| --- |" + " --- |" * len(ROUTES)]
    lines += [f"| {e} | " + " | ".join(str(s["route_confusion"][e].get(a, 0)) for a in ROUTES) + " |"
              for e in ROUTES if e in s["route_confusion"]]
    lines += ["", "| Case | Category | Result | Seconds |", "| --- | --- | --- | --- |"]
    lines += [f"| {r['id']} | {r['category']} | {'PASS' if r['passed'] else 'FAIL: ' + '; '.join(r['errors'])[:200]} | {r['seconds']} |"
              for r in results]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
