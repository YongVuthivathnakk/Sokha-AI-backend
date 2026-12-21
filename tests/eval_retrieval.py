import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rag_core
from retrieval_preview import write_evaluation_preview


def main():
    parser = argparse.ArgumentParser(description="Evaluate bilingual document search")
    parser.add_argument("--answers", action="store_true", help="Also call Gemini; uses API quota")
    parser.add_argument("--min-hit-rate", type=float, default=0.8)
    parser.add_argument("--min-chunk-hit-rate", type=float, default=0.8)
    parser.add_argument("-k", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.min_hit_rate <= 1:
        parser.error("--min-hit-rate must be between 0 and 1")
    if not 0 <= args.min_chunk_hit_rate <= 1:
        parser.error("--min-chunk-hit-rate must be between 0 and 1")
    if not 1 <= args.k <= 10:
        parser.error("-k must be between 1 and 10")
    cases = json.loads((ROOT / "tests" / "eval_questions.json").read_text(encoding="utf-8"))
    if not any(case.get("expected_doc") for case in cases):
        parser.error("Evaluation needs at least one question with an expected document")
    config = rag_core.settings()
    indexed_fingerprint = (rag_core.ready_collection().metadata or {}).get("data_sha256")
    results = []
    for case in cases:
        started = perf_counter()
        hits = rag_core.retrieve(case["q"], args.k)
        item = {**case, "top_score": hits[0]["score"] if hits else None,
                "retrieval_ms": round((perf_counter() - started) * 1000, 2),
                "retrieved_ids": [h["id"] for h in hits]}
        expected = case.get("expected_doc")
        item["doc_hit"] = any(h["meta"]["doc_title"] == expected for h in hits) if expected else None
        item["chunk_hit"] = case.get("expected_chunk") in item["retrieved_ids"] if expected else None
        retained = [h for h in hits if h["score"] >= config["threshold"]]
        item["retained_chunk_hit"] = (
            any(h["id"] == case.get("expected_chunk") for h in retained) if expected else None
        )
        item["threshold_refusal"] = not retained
        if args.answers:
            answer = rag_core.generate(case["q"], retained) if retained else rag_core.no_answer(case["q"])
            item["answer"] = answer
            item["source_check"] = (
                any(s["doc_title"] == expected for s in answer["sources"])
                if expected else answer == rag_core.no_answer(case["q"])
            )
        results.append(item)
        score = f"{item['top_score']:.3f}" if item["top_score"] is not None else "N/A"
        status = ("YES" if item["chunk_hit"] else "CHUNK MISS") if expected else (
            "REFUSED" if item["threshold_refusal"] else "SENT TO LLM"
        )
        print(f"Question {len(results):02d} | {status} | {score}")
    relevant = [r for r in results if r["expected_doc"]]
    rate = sum(r["doc_hit"] for r in relevant) / len(relevant)
    chunk_rate = sum(r["chunk_hit"] for r in relevant) / len(relevant)
    retained_rate = sum(r["retained_chunk_hit"] for r in relevant) / len(relevant)
    off_topic = [r for r in results if not r["expected_doc"]]
    refused = sum(r["threshold_refusal"] for r in off_topic)
    passed = (
        rate >= args.min_hit_rate and chunk_rate >= args.min_chunk_hit_rate
        and retained_rate >= args.min_chunk_hit_rate and refused == len(off_topic)
        and (not args.answers or all(r["source_check"] for r in results))
    )
    report = {
        "time_utc": datetime.now(timezone.utc).isoformat(), "model": config["model"],
        "data_sha256": indexed_fingerprint,
        "k": args.k, "min_score": config["threshold"],
        "doc_hit_rate": rate, "chunk_hit_rate": chunk_rate,
        "retained_chunk_hit_rate": retained_rate,
        "off_topic_refused": refused, "off_topic_total": len(off_topic), "passed": passed,
        "answers_tested": args.answers, "results": results,
    }
    output = ROOT / "outputs" / "evaluation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    browser_report = write_evaluation_preview(report, output.with_suffix(".html"))
    print(f"Document hit rate: {rate:.1%}; exact chunk hit rate: {chunk_rate:.1%}")
    print(f"Retained chunk hit rate: {retained_rate:.1%}; off-topic threshold refusals: {refused}/{len(off_topic)}")
    print(f"Report: {output}")
    print(f"Browser report: {browser_report}")
    if not args.answers:
        print("Threshold refusals were checked. Gemini grounding and answer accuracy were not tested.")
    else:
        print("Source checks do not prove answer accuracy; review the saved answers.")
    return 0 if passed else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except Exception:
        print("Evaluation failed. Check setup, index, and Gemini settings; no passing result was recorded.", file=sys.stderr)
        sys.exit(1)
