import json  # turns python data into text and back
import os  # makes folders and files
import urllib.parse  # makes text safe for web addresses
import urllib.request  # python's built-in "fetch"

NOTES_DIR = "notes"  # all notes live here


def add_note(title, text):
    os.makedirs(NOTES_DIR, exist_ok=True)
    path = os.path.join(NOTES_DIR, os.path.basename(title) + ".md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return "saved " + path


def list_notes():
    if not os.path.exists(NOTES_DIR):
        return "no notes yet"
    names = [n[:-3] for n in os.listdir(NOTES_DIR) if n.endswith(".md")]
    return ", ".join(names) or "no notes yet"


def read_note(title):
    path = os.path.join(NOTES_DIR, os.path.basename(title) + ".md")
    if not os.path.exists(path):
        return "no note called " + title
    with open(path, encoding="utf-8") as f:
        return f.read()


def search_wikipedia(topic):
    title = urllib.parse.quote(topic.replace(" ", "_"))
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + title
    req = urllib.request.Request(url, headers={"User-Agent": "agentnote-demo"})
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
        return data.get("extract", "no summary found")[:3000]
    except Exception:
        return "couldn't find a wikipedia page for " + topic


# tool name -> real function
TOOL_FUNCTIONS = {
    "add_note": add_note,
    "list_notes": list_notes,
    "read_note": read_note,
    "search_wikipedia": search_wikipedia,
}


# builds one menu entry for the model
def tool(name, description, params=None):
    params = params or []
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {p: {"type": "string"} for p in params},
                "required": params,
            },
        },
    }


# the menu the model sees
TOOLS = [
    tool("add_note", "Save a note. title: short, no spaces", ["title", "text"]),
    tool("list_notes", "List the titles of all saved notes"),
    tool("read_note", "Read one note by its title", ["title"]),
    tool("search_wikipedia", "Get a short Wikipedia summary of a topic", ["topic"]),
]