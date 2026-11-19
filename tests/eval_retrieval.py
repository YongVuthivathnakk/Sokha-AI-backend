import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rag_core


def main():
    parser = argparse.ArgumentParser(description="Evaluate bilingual document search")
    parser.add_argument("--answers", action="store_true", help="Also call Gemini; uses API quota")
    parser.add_argument("--min-hit-rate", type=float, default=0.8)
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.min_hit_rate <= 1:
        parser.error("--min-hit-rate must be between 0 and 1")
    cases = json.loads((ROOT / "tests" / "eval_questions.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        hits = rag_core.retrieve(case["q"], args.k)
        item = {**case, "top_score": hits[0]["score"] if hits else None,
                "retrieved_ids": [h["id"] for h in hits]}
        expected = case.get("expected_doc")
        item["doc_hit"] = any(h["meta"]["doc_title"] == expected for h in hits) if expected else None
        item["chunk_hit"] = case.get("expected_chunk") in item["retrieved_ids"] if expected else None
        if args.answers:
            answer = rag_core.ask(case["q"], args.k)
            item["answer"] = answer
            item["source_check"] = (
                any(s["doc_title"] == expected for s in answer["sources"])
                if expected else answer == rag_core.no_answer(case["q"])
            )
        results.append(item)
        print(f"{'YES' if item['doc_hit'] else 'NO' if expected else 'OFF-TOPIC'} | "
              f"{item['top_score']:.3f} | {case['q']}")
    relevant = [r for r in results if r["expected_doc"]]
    rate = sum(r["doc_hit"] for r in relevant) / len(relevant)
    chunk_rate = sum(r["chunk_hit"] for r in relevant) / len(relevant)
    report = {
        "time_utc": datetime.now(timezone.utc).isoformat(), "model": rag_core.settings()["model"],
        "k": args.k, "min_score": rag_core.settings()["threshold"],
        "doc_hit_rate": rate, "chunk_hit_rate": chunk_rate,
        "answers_tested": args.answers, "results": results,
    }
    output = ROOT / "outputs" / "evaluation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Document hit rate: {rate:.1%}; exact chunk hit rate: {chunk_rate:.1%}")
    print(f"Report: {output}")
    if not args.answers:
        print("Off-topic answers and answer accuracy are not tested without --answers.")
    else:
        print("Source checks do not prove answer accuracy; review the saved answers.")
    passed = rate >= args.min_hit_rate and (not args.answers or all(r["source_check"] for r in results))
    return 0 if passed else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except Exception:
        print("Evaluation failed. Check setup, index, and Gemini settings; no passing result was recorded.", file=sys.stderr)
        sys.exit(1)
