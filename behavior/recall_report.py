#!/usr/bin/env python3
"""Aggregate results/recall/runs.jsonl into results/recall/summary.json and summary.md (no model calls).
Pass = answer field matches the expected value; abstentions fail. Infrastructure failures are counted apart."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "recall"
ARMS = (("R", "recall (whole history, one request)"), ("V", "agent's own view after compaction"),
        ("C", "small-context rival (64K per call)"))


def main() -> None:
    manifest = json.loads((HERE / "recall-manifest.json").read_text())
    last = {}
    for line in (OUT / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        last[(r["arm"], r["q"], r["rep"])] = r
    s = {"questions": {}, "arms": {}}
    for q in manifest["questions"]:
        s["questions"][q["id"]] = {a: sum(bool(last.get((a, q["id"], i), {}).get("passed")) for i in range(3)) for a, _ in ARMS}
    for a, name in ARMS:
        rs = [r for (arm, _, _), r in last.items() if arm == a]
        done = [r for r in rs if r["status"] == "ok"]
        s["arms"][a] = {
            "name": name, "runs": len(rs), "completed": len(done), "passed": sum(bool(r.get("passed")) for r in done),
            "abstained": sum(bool(r.get("abstained")) for r in done),
            "timeouts": sum(r["status"] == "timeout" for r in rs), "errors": sum(r["status"] == "error" for r in rs),
            "tokens_in": sum(r.get("tokens_in") or 0 for r in rs), "calls": sum(r.get("calls") or 0 for r in rs),
            "wall_seconds": round(sum(r.get("wall_seconds") or 0 for r in rs), 1),
            "questions_solved": sum(v[a] >= 2 for v in s["questions"].values()),
        }
    rq = [r for (arm, _, _), r in last.items() if arm == "R" and r["status"] == "ok"]
    s["recall_quote_status"] = {k: sum(r.get("quote_status") == k for r in rq) for k in ("verified", "flagged", "unsupported", "abstained")}
    s["recall_passed_and_verified"] = sum(bool(r.get("passed")) and r.get("quote_status") == "verified" for r in rq)
    # post-hoc reading, NOT the frozen rule: every exact-detail truth is the trailing EMPTY numbered line the Read tool
    # prints, and many wrong answers are N-1 (the last line with text). Accept N or N-1 here, labelled as such.
    import re
    post = {a: 0 for a, _ in ARMS}
    for (arm, qid, _), r in last.items():
        q = next(x for x in manifest["questions"] if x["id"] == qid)
        if r["status"] != "ok" or r.get("abstained"):
            continue
        if q["kind"] == "exact detail":
            m = re.search(r'"answer":\s*"?(\d+)', r.get("answer", "")) or re.match(r"\s*(\d+)", r.get("answer", ""))
            post[arm] += bool(m) and int(m.group(1)) in (int(q["expect"]), int(q["expect"]) - 1)
        else:
            post[arm] += bool(r.get("passed"))
    s["post_hoc_lenient_passed"] = post
    (OUT / "summary.json").write_text(json.dumps(s, indent=1))
    lines = ["| Question | " + " | ".join(n for _, n in ARMS) + " |", "|---|---|---|---|"]
    for q in manifest["questions"]:
        lines.append(f"| {q['id']} ({q['kind']}) | " + " | ".join(f"{s['questions'][q['id']][a]}/3" for a, _ in ARMS) + " |")
    lines.append("")
    for a, _ in ARMS:
        x = s["arms"][a]
        lines.append(f"{a}: passed {x['passed']} of {x['completed']} completed runs; questions solved (2 of 3 runs) {x['questions_solved']} of "
                     f"{len(manifest['questions'])}; abstained {x['abstained']}; timeouts {x['timeouts']}, errors {x['errors']}; "
                     f"{x['calls']} calls, {x['tokens_in']:,} input tokens, {x['wall_seconds']} s.")
    qs = s["recall_quote_status"]
    lines.append(f"Recall quote check: {qs['verified']} verified, {qs['flagged']} flagged, {qs['unsupported']} unsupported, "
                 f"{qs['abstained']} abstained; {s['recall_passed_and_verified']} runs were both correct and fully quote-verified.")
    lines.append("Post-hoc reading (not the frozen rule; for exact-detail questions the expected number is the trailing empty line the Read "
                 "tool prints, so N-1 is also accepted): " + ", ".join(f"{a} {post[a]} of {s['arms'][a]['completed']}" for a, _ in ARMS) + " completed runs.")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
