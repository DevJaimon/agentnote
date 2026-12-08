#chatloop with ollama

"""
A simple chat loop with a local model.

    1. Read what you type
    2. Add it to the message history
    3. Send the whole history to the model (REST API)
    4. Print the reply, add it to the history, and repeat

Default backend: gemma4:e2b on Ollama   (ollama pull gemma4:e2b)
Other backend:   qwen3-4b-thinking-2507 on LM Studio (start its local server)

Run:   python chat_loop.py
       BACKEND=lmstudio python chat_loop.py
Type "quit" to stop.
"""
import os

import requests

BACKEND = os.getenv("BACKEND", "ollama")  # "ollama" or "lmstudio"


def ask_ollama(messages):
    """Ollama's chat API: send the history, get one reply back."""
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={"model": "gemma4:e2b", "messages": messages, "stream": False},
        timeout=300,
    )
    # response.raise_for_status()
    return response.json()["message"]["content"]


def ask_lmstudio(messages):
    """LM Studio's OpenAI-compatible chat API."""
    response = requests.post(
        "http://localhost:1234/v1/chat/completions",
        json={"model": "qwen3-4b-thinking-2507", "messages": messages},
        timeout=300,
    )
    response.raise_for_status()
    reply = response.json()["choices"][0]["message"]["content"]
    # Thinking models may include their reasoning before </think>: keep only the answer.
    return reply.split("</think>")[-1].strip()


ask = ask_lmstudio if BACKEND == "lmstudio" else ask_ollama

# The history. The system prompt sets the assistant's role.
messages = [
    {"role": "system", "content": "You are a friendly assistant. Keep answers short."}
]

print(f"Chatting via {BACKEND}. Type 'quit' to stop.\n")

while True:
    user_input = input("You: ").strip()           # 1. read input
    if user_input.lower() in ("quit", "exit"):
        break
    if not user_input:
        continue

    messages.append({"role": "user", "content": user_input})       # 2. add to history
    reply = ask(messages)                                           # 3. call the model
    messages.append({"role": "assistant", "content": reply})       # 4. remember the reply
    print(f"Bot: {reply}\n")                                        #    and print it
