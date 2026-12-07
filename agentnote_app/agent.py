import json  # turns python data into text and back
import urllib.request  # python's built-in way to call a web address
import os # lets python make folders and files

# where LM Studio is listening, and which model to use (Note- LM studio model name doesnt have to be mentioned as it picks up from whatevers running)
URL = "http://localhost:1234/v1/chat/completions"
MODEL = "qwen/qwen3-4b"

# Messages function takes a list of messages and sends them to the model, returning the model's reply
def ask_model(messages):
    # pack the model name + chat into json bytes
    body = json.dumps({"model": MODEL, "messages": messages}).encode()
    # build the request: where it goes, what's inside, and that it's json
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    # send it, wait, and turn the reply back into python data
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read())
    # dig out just the words the model said
    return data["choices"][0]["message"]["content"]


# only runs when you start this file directly
if __name__ == "__main__":
   chat = []  # An empty list that holds the whole conversation, this is the agent's memory. 
   while True:
       user_text = input("You: ")
       if user_text == "quit":
           break
       chat.append({"role": "user", "content": user_text}) # Add the user's message to the chat history
       reply = ask_model(chat) # Sends the whole chat back to the model, so it can remember what was said before
       chat.append({"role": "assistant", "content": reply}) # Add the model's reply to the chat history
       print("bot", reply) # Show the model's reply to the user
       