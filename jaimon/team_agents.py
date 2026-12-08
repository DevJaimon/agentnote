"""
A multi-agent team in plain Python: no frameworks, just functions and a loop.

    Researcher -> lists key facts about the topic
    Writer     -> turns the facts into a short paragraph
    Reviewer   -> says APPROVED, or sends the draft back with fixes

Each agent is the same model (gemma4:e2b on Ollama) with a different job description.

Run:  python team_agents.py "why is the sky blue?"
"""
import sys

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e2b"
MAX_REVISIONS = 2


def ask(job, task):
    """One agent = the model + a job description (system prompt)."""
    response = requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "stream": False, "messages": [
            {"role": "system", "content": job},
            {"role": "user", "content": task},
        ]},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


# ---------------------------------------------------------------------------
# The three agents
# ---------------------------------------------------------------------------
def researcher(topic):
    return ask("You are a careful researcher.",
               f"List 5 short, accurate bullet-point facts a beginner should know about: {topic}")


def writer(topic, facts, feedback=None):
    task = f"Write a short, friendly paragraph (max 120 words) about: {topic}\n\nUse these facts:\n{facts}"
    if feedback:
        task += f"\n\nAn editor asked for these fixes:\n{feedback}"
    return ask("You are a clear, friendly writer for beginners.", task)


def reviewer(facts, draft):
    return ask("You are a strict editor.",
               "Check this draft against the facts. If it is accurate and clear, "
               "reply with exactly: APPROVED. Otherwise reply with a short list of fixes.\n\n"
               f"Facts:\n{facts}\n\nDraft:\n{draft}")


# ---------------------------------------------------------------------------
# The workflow: plain Python
# ---------------------------------------------------------------------------
topic = " ".join(sys.argv[1:]) or "How do rainbows form?"

print("🔎 Researcher is gathering facts...")
facts = researcher(topic)
print(facts)

feedback = None
for round_number in range(1, MAX_REVISIONS + 2):        # first draft + up to 2 revisions
    print(f"\n✍️  Writer is drafting (round {round_number})...")
    draft = writer(topic, facts, feedback)
    print(draft)

    print("\n🧐 Reviewer is checking the draft...")
    verdict = reviewer(facts, draft)
    if verdict.upper().startswith("APPROVED"):
        print("✅ Approved!")
        break
    print(f"🔁 Needs changes:\n{verdict}")
    feedback = verdict                                   # send it back to the writer

print("\n" + "=" * 60 + "\nFINAL ARTICLE\n" + "=" * 60)
print(draft)
