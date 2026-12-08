"""
Give the agent memory.

Short-term memory: the messages list (trimmed so it fits the context window).
Long-term memory:  facts saved to memory.json, loaded again on the next run.

    - The model calls the remember(fact) tool to save something important.
    - At start-up we load every saved fact into the system prompt.

Needs Ollama with gemma4:e2b (ollama pull gemma4:e2b).
Run:  python memory_agent.py
Try:  "My name is Sam."  then type quit, run it again, and ask "What's my name?"
"""
import json
from pathlib import Path

import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e2b"
MEMORY_FILE = Path(__file__).with_name("memory.json")
MAX_HISTORY = 20  # short-term memory: keep only the last 20 messages


# ---------------------------------------------------------------------------
# 1. Long-term memory: a JSON file of facts
# ---------------------------------------------------------------------------
def load_memories():
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text())
    return []


def remember(fact):
    """Tool: save a fact for future conversations."""
    memories = load_memories()
    if fact not in memories:
        memories.append(fact)
        MEMORY_FILE.write_text(json.dumps(memories, indent=2))
    return f"Saved: {fact}"


TOOLS = {"remember": remember}
TOOL_SPECS = [{
    "type": "function",
    "function": {
        "name": "remember",
        "description": "Save an important fact about the user for future conversations, "
                       "for example their name or preferences.",
        "parameters": {
            "type": "object",
            "properties": {"fact": {"type": "string", "description": "The fact to save"}},
            "required": ["fact"],
        },
    },
}]


# ---------------------------------------------------------------------------
# 2. Short-term memory: trim the history so it fits the context window
# ---------------------------------------------------------------------------
def trim(messages):
    system, rest = messages[0], messages[1:]
    if len(rest) > MAX_HISTORY:
        cut = len(rest) - MAX_HISTORY
        while cut > 0 and rest[cut]["role"] != "user":  # start on a user turn
            cut -= 1
        rest = rest[cut:]
    return [system] + rest


def ask(messages):
    response = requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "messages": messages, "tools": TOOL_SPECS, "stream": False},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["message"]


# ---------------------------------------------------------------------------
# 3. Start-up: put saved memories into the system prompt
# ---------------------------------------------------------------------------
memories = load_memories()
system_prompt = ("You are a friendly assistant. When the user tells you something "
                 "worth remembering, call the remember tool.")
if memories:
    system_prompt += "\nThings you remember about the user:\n- " + "\n- ".join(memories)

messages = [{"role": "system", "content": system_prompt}]
print(f"Agent with memory ({len(memories)} saved facts). Type 'quit' to stop.\n")

# ---------------------------------------------------------------------------
# 4. The agent loop, same as before
# ---------------------------------------------------------------------------
while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ("quit", "exit"):
        break
    if not user_input:
        continue
    messages.append({"role": "user", "content": user_input})

    for _ in range(5):
        messages = trim(messages)
        message = ask(messages)
        messages.append(message)
        tool_calls = message.get("tool_calls")
        if not tool_calls:
            print(f"Bot: {message.get('content', '')}\n")
            break
        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            try:
                result = TOOLS[name](**args)
            except Exception as error:
                result = f"Error: {error}"
            print(f"  [memory] {name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_name": name, "content": result})
    else:
        print("Bot: Sorry, I couldn't finish that in 5 steps.\n")
