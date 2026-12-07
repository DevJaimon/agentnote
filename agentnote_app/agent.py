import json  # turns python data into text and back
import urllib.request  # python's built-in way to call a web address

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
    # a one-message chat from you
    chat = [{"role": "user", "content": "Say Hi!"}]
    # ask the model and show what it said
    print(ask_model(chat))