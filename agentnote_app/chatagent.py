import json  # turns python data into text and back
import urllib.request  # python's built-in way to call a web address
from tools import TOOLS, TOOL_FUNCTIONS  # our tools live in tools.py

# where LM Studio is listening, and which model to use
URL = "http://localhost:1234/v1/chat/completions"
MODEL = "qwen/qwen3-4b"

# the agent's job description
SYSTEM_PROMPT = "You are agentnote, a note-taking assistant. Use your tools to save, list, read notes and search wikipedia. Keep replies short."


# sends the chat + tool menu to the model and returns its reply
def ask_model(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "tools": TOOLS}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read())
    return data["choices"][0]["message"]  # whole message, since it might be a tool request


# only runs when you start this file directly
if __name__ == "__main__":
    chat = [{"role": "system", "content": SYSTEM_PROMPT}]  # the agent's memory
    while True:
        user_text = input("You: ")
        if user_text == "quit":
            break
        chat.append({"role": "user", "content": user_text})

        while True:  # keep going until the model stops asking for tools
            reply = ask_model(chat)
            chat.append(reply)

            if not reply.get("tool_calls"):  # no tool needed, so show the answer
                print("bot:", reply["content"])
                break

            for call in reply["tool_calls"]:  # run each tool it asked for
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"] or "{}")
                print(f"[agent -> program] {name} {args}")
                result = TOOL_FUNCTIONS[name](**args)
                print(f"[program -> agent] {result[:100]}")
                chat.append({"role": "tool", "tool_call_id": call["id"], "content": result})