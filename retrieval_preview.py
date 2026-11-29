import base64
from html import escape
from pathlib import Path
from string import Template


def write_preview(
    question, hits, output, *, title="Sokha document search",
    note="Original document passages, displayed with a Khmer-capable font. No AI answer has been generated.",
    item_label="Source",
):
    font = Path(__file__).resolve().parent / "assets" / "fonts" / "NotoSansKhmer.ttf"
    encoded_font = base64.b64encode(font.read_bytes()).decode("ascii")
    font_face = (
        '@font-face { font-family: "Sokha Khmer"; '
        f'src: url("data:font/ttf;base64,{encoded_font}") format("truetype"); '
        'font-weight: 100 900; font-display: swap; }'
    )
    articles = []
    for number, hit in enumerate(hits, 1):
        meta = hit["meta"]
        language = "km" if meta.get("language") == "km" else "en"
        paragraphs = "\n".join(
            f"<p>{escape(paragraph)}</p>"
            for paragraph in hit["text"].split("\n\n") if paragraph.strip()
        )
        score = f'{hit["score"]:.3f}' if hit["score"] is not None else "N/A"
        articles.append(
            f'<article lang="{language}"><div class="label">{escape(item_label)} {number} · '
            f'Similarity {score}</div>'
            f'<h2>{escape(str(meta.get("doc_title", "")))}</h2>'
            f'<div class="label">{escape(str(meta.get("section", "")))}</div>'
            f'<div class="passage">{paragraphs}</div></article>'
        )
    document = Template("""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title</title>
<style>
$font_face
body { margin: 0; color: #202020; background: #fff; font-family: "Segoe UI", sans-serif; }
main { max-width: 880px; margin: 48px auto; padding: 0 28px; }
h1 { font-size: 28px; line-height: 1.5; font-weight: 600; }
h2 { font-size: 24px; line-height: 1.8; font-weight: 700; margin: 12px 0; }
article { padding: 28px 0; border-top: 1px solid #ddd; }
[lang="km"], .question { font-family: "Sokha Khmer", "Khmer UI", "Leelawadee UI", sans-serif; }
.passage { font-size: 23px; line-height: 2; overflow-wrap: break-word; }
.passage p { white-space: pre-wrap; margin: 18px 0; }
.label, .note { font-family: "Segoe UI", sans-serif; font-size: 15px; line-height: 1.7; color: #555; }
@media (max-width: 600px) { main { margin: 24px auto; padding: 0 18px; } }
</style></head><body><main>
<h1>$title</h1><p class="note">$note</p>
<h2 class="question">$question</h2>
$articles
</main></body></html>""").substitute(
        question=escape(question),
        articles="\n".join(articles) or '<p class="note">No passages found.</p>',
        font_face=font_face,
        title=escape(title), note=escape(note),
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    return output


def write_evaluation_preview(report, output):
    hits = []
    for result in report["results"]:
        expected = result.get("expected_doc")
        if expected:
            status = "PASS" if result["retained_chunk_hit"] else "EXACT CHUNK MISS"
            text = (
                f"Expected document:\n{expected}\n\n"
                f"Document found: {'YES' if result['doc_hit'] else 'NO'}\n"
                f"Exact chunk found: {'YES' if result['chunk_hit'] else 'NO'}\n"
                f"Exact chunk above threshold: {'YES' if result['retained_chunk_hit'] else 'NO'}"
            )
        else:
            status = "REFUSED" if result["threshold_refusal"] else "ABOVE THRESHOLD"
            text = "Off-topic question.\nThreshold rejection: " + (
                "YES" if result["threshold_refusal"] else "NO"
            )
        if result.get("answer"):
            text += "\n\nGenerated answer:\n" + result["answer"]["answer"]
        language = "km" if any("\u1780" <= char <= "\u17ff" for char in result["q"] + text) else "en"
        hits.append({
            "score": result["top_score"], "text": text,
            "meta": {"doc_title": result["q"], "section": status, "language": language},
        })
    summary = (
        f"Document hits: {report['doc_hit_rate']:.0%} · "
        f"Exact chunk hits: {report['chunk_hit_rate']:.0%} · "
        f"Off-topic refusals: {report['off_topic_refused']}/{report['off_topic_total']}"
    )
    note = "Overall result: " + ("PASS." if report["passed"] else "FAIL.")
    note += " Source checks do not prove answer accuracy." if report["answers_tested"] else " No Gemini API calls were made."
    return write_preview(
        summary, hits, output, title="Sokha retrieval evaluation", note=note, item_label="Question"
    )
