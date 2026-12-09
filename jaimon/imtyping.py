import requests

BACKEND = "ollama"

def ask_ollama(messages):
    #send with history
   response = requests.post(
      "http://localhost:11434/api/chat",
      json={"model": "gemma4:e2b", "messages": messages, "stream": False},
      timeout=300,
   ) 
   response.raise_for_status()
   return response.json()["message"]["content"]

def ask_lmstudio(messages):
    response = requests.post(
           "http://localhost:1234/v1/chat/completions",
           json={"model": "qwen3-4b-thinking-2507", "messages": messages},
           timeout=300,
       )
    reply = response.json()["choices"][0]["message"]["content"]
    return reply.split("</think>")[-1].strip()



messages = [
   {
       "role":"system",
       "content":"you are a friendly assistant. keep anwers short."
   }

]
#we have a messege template now

ask = ask_lmstudio if BACKEND == "lmstudio" else ask_ollama

while True:
    user_input = input("you: ").strip()
    if user_input.lower() in ("quit","exit"):
        break
    if not user_input:
        continue

    messages.append({"role":"user","content":user_input}) 
    reply = ask(messages)
    messages.append({"role":"assistant","content":reply})
    print(f"bot: {reply}\n")












