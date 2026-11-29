import re


def greeting(question):
    value = question.strip().lower().rstrip("!?។ .")
    if value in {"hello", "hi", "hey", "good morning", "good afternoon", "help", "what can you do"}:
        return {"answer": "Hello! I'm Sokha AI. I can answer questions about your business documents, "
                "compare information, and show supporting passages. Ask about a business, pricing, or marketing topic.",
                "sources": []}
    if value in {"សួស្តី", "សួស្ដី", "ជំរាបសួរ", "ជម្រាបសួរ", "អ្នកអាចជួយអ្វីខ្លះ"}:
        return {"answer": "សួស្តី! ខ្ញុំគឺ Sokha AI។ ខ្ញុំអាចជួយឆ្លើយសំណួរអំពីឯកសារអាជីវកម្ម "
                "តម្លៃ និងការធ្វើទីផ្សារ ព្រមទាំងបង្ហាញប្រភពព័ត៌មាន។ តើអ្នកចង់សួរអំពីអ្វី?", "sources": []}
    return None


def followup_query(question, history):
    if not history or len(question) > 200:
        return question
    references = re.search(r"\b(it|its|they|their|that|those|this|these|what about|how about|and)\b|ចុះ|វា|នោះ", question, re.I)
    if not references:
        return question
    previous = history[-1]
    documents = ", ".join(previous.get("documents", []))[:300]
    return f"{question}\nPrevious question: {previous['question'][:500]}\nDocuments: {documents}"
