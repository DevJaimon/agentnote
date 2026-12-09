import json
from pathlib import Path
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e2b"
MEMORY_FILE = Path(__file__).with_name("memory.json")
MAX_HISTORY = 20

def load_memories():
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text())
    return []

def remember(fact):
    memories = load_memories()
    if fact not in memories:
        memories.append(fact)
        MEMORY_FILE.write_text(json.dumps(memories,indent=2))
    return f"Saved: {fact}"


TOOLS = { "remember": remember}

TOOL_SPECS = [
    {
        "type":"function",
        "function": {
            "name":"remember",
            "description": "Save an important fact the user for future conversations, "
            "for example their name or preferences.",
            "properties": {
                "fact": {
                    "type": "string",
                    "description":"The fact to save",
                     },
            
            "required":["fact"]
            },
        },
    }
]

def trim(messages):
    system, rest = messages[0], messages[1:]
    if len(rest) > MAX_HISTORY:
        cut = len(rest) - MAX_HISTORY
        while cut > 0 and rest[cut]["role"] != "user":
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

memories = load_memories()
system_prompt = ("You are a friendly assistant. When the user tells you something "
                 "worth remembering, call the remember tool.")
if memories:
    system_prompt += "\n Things you remember about the user:\n- "+ "\n- ".join(memories)
messages = [{"role": "system", "content": system_prompt}]
print(f"Agent with memory ({len(memories)} saved facts). Type 'quit' to stop.\n")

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