import re


# Greetings and help requests are answered here, without searching or calling an LLM:
# instant, free, and they work even before the index is ready. A greeting is answered with
# the same greeting (hi → "Hi!"), so different greetings get different replies.
GREETINGS = {
    "hello": "Hello", "hi": "Hi", "hey": "Hey", "good morning": "Good morning",
    "good afternoon": "Good afternoon", "good evening": "Good evening",
}
KHMER_GREETINGS = {"សួស្តី": "សួស្តី", "សួស្ដី": "សួស្តី", "ជំរាបសួរ": "ជំរាបសួរ", "ជម្រាបសួរ": "ជំរាបសួរ"}
HELP = {"help", "what can you do"}
KHMER_HELP = {"ជួយ", "អ្នកអាចជួយអ្វីខ្លះ"}


def greeting(question):
    value = question.strip().lower().rstrip("!?។ .")
    if value in GREETINGS:
        return {"answer": f"{GREETINGS[value]}! I'm Sokha AI, your business document assistant. "
                "What would you like to know? For example: \"How much is WERead VIP?\" or "
                "\"What are the steps to start Parking Cafe?\"", "sources": []}
    if value in HELP:
        return {"answer": "I'm Sokha AI. I answer questions from your business documents in English "
                "or Khmer, compare information such as prices and plans, and show the passages I used "
                "as [Source N] links. Ask about a business, pricing, or marketing topic.", "sources": []}
    if value in KHMER_GREETINGS:
        return {"answer": f"{KHMER_GREETINGS[value]}! ខ្ញុំគឺ Sokha AI ជំនួយការឯកសារអាជីវកម្មរបស់អ្នក។ "
                "តើអ្នកចង់ដឹងអំពីអ្វី? ឧទាហរណ៍៖ \"តម្លៃ WERead VIP ប៉ុន្មាន?\"", "sources": []}
    if value in KHMER_HELP:
        return {"answer": "ខ្ញុំគឺ Sokha AI។ ខ្ញុំអាចជួយឆ្លើយសំណួរអំពីឯកសារអាជីវកម្ម "
                "តម្លៃ និងការធ្វើទីផ្សារ ជាភាសាខ្មែរ ឬអង់គ្លេស ព្រមទាំងបង្ហាញប្រភពព័ត៌មាន។ តើអ្នកចង់សួរអំពីអ្វី?",
                "sources": []}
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
