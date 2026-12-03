import csv
from pathlib import Path
from .config import GROQ_API_KEY, GROQ_MODEL

POLICY = ("Annual leave policy: Full-time employees receive 18 days of paid annual leave per "
          "calendar year. Leave requests must be submitted to the manager at least 5 working "
          "days before the first day of leave. A maximum of 5 consecutive working days may be "
          "taken without additional HR approval. Unused annual leave may carry over up to "
          "3 days into the next calendar year, and carried-over days must be used by 31 March.")
QUESTIONS = [
 "How many paid annual leave days does a full-time employee receive each year?",
 "How many working days in advance must an employee submit a leave request?",
 "What is the maximum consecutive leave allowed without extra HR approval?",
 "How many unused leave days can be carried over?",
 "What is the deadline to use carried-over leave?"
]
OFFLINE_ANSWERS = [
 "18 days of paid annual leave per calendar year.",
 "At least 5 working days before the first day of leave.",
 "A maximum of 5 consecutive working days.",
 "Up to 3 unused days.",
 "By 31 March of the next calendar year."
]

def ask_llm(question, context=None):
    if not GROQ_API_KEY:
        return "I don't know; the private policy text was not provided." if context is None else OFFLINE_ANSWERS[QUESTIONS.index(question)]
    from groq import Groq
    prompt = f"Question: {question}\n"
    prompt += "No private policy text is available." if context is None else f"Private policy:\n{context}"
    result = Groq(api_key=GROQ_API_KEY).chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role":"system","content":"Answer only from supplied information. If unavailable, say you do not know; never guess."},
                  {"role":"user","content":prompt}], temperature=0)
    return result.choices[0].message.content.strip()

def main():
    project = Path(__file__).resolve().parents[1]
    out = project / "outputs" / "task1_comparison.csv"
    out.parent.mkdir(exist_ok=True)
    mode = "Groq LLM" if GROQ_API_KEY else "OFFLINE DEMO (not an LLM)"
    print(f"Task 1 mode: {mode}")
    rows = []
    for q in QUESTIONS:
        before, after = ask_llm(q), ask_llm(q, POLICY)
        rows.append({"question":q, "before_context":before,
                     "before_label":"unknown" if "don't know" in before.lower() else "review",
                     "after_context":after, "after_label":"correct (verify against policy)"})
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("\nRAG idea: question -> retrieve facts -> prompt -> grounded answer")
    for i, row in enumerate(rows, 1):
        print(f"\n{i}. {row['question']}\n   Before: {row['before_context']}\n   After:  {row['after_context']}")
    print(f"\nSaved comparison table: {out}")
    print("\nWhy RAG is preferred over fine-tuning for changing company knowledge:")
    for reason in [
      "Update the source documents and index instead of retraining model weights.",
      "Retrieve current facts at question time, helping answers stay up to date.",
      "Show retrieved passages as evidence to improve grounding and traceability.",
      "Index updates are generally faster and cheaper than repeated fine-tuning.",
      "Apply document access rules during retrieval rather than embedding private facts in model weights."
    ]: print("- " + reason)

if __name__ == "__main__":
    main()
