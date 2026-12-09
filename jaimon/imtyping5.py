import sys
import requests

#VARIABLES

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e2b"
MAX_REVISIONS = 2

def ask(job,task):
    response  = requests.post(
        OLLAMA_URL,
        json = {
            "model":MODEL, 
            "stream":False, 
            "messages": [ 
                {"role":"system","content":job},
                {"role":"user","content":task},
             
            ],
        },
        timeout=300
    )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()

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
