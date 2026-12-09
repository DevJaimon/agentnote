from datetime import datetime
import requests
import ast
import operator

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e2b"

OPS = {
    ast.Add:operator.add,
    ast.Sub:operator.sub,
    ast.Mult:operator.mul,
    ast.Div:operator.truediv,
    ast.Pow:operator.pow,
    ast.USub:operator.neg
    
}

def calculate(expression):
    """Safely work out a maths expression like '23 * 47'."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.operand))
        raise ValueError("Only numbers and + - * / ** are allowed")
    return str(ev(ast.parse(expression, mode="eval").body))


def get_current_time():
    """Return the current date and time."""
    return datetime.now().strftime("%A %d %B %Y, %H:%M")

TOOLS = {
    "calculate": calculate,
    "get_current_time":get_current_time
}

TOOL_SPECS = [
{
    "type":"function",
    "function":{
        "name":"calculate",
        "description":"work out a maths expression, for example '23 * 47'.",
            "parameters":{
                "type":"object",
                "properties":{
                    "expression": {
                        "type":"string",
                        "description":"The math to work out"
                    }
                }
            }
    }
},
{
    "type": "function",
    "function": {
        "name":"get_current_time",
        "description":"Get the current date and time",
        "parameters":{
            "type":"object",
            "properties":{}
        }
    }
} 
]

def ask(messages):
    response = requests.post(
        OLLAMA_URL,
        json= {"model": MODEL,
               "messages": messages,
               "tools":TOOL_SPECS,
               "stream": False},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["message"]


messages = [
    {
        "role":"system",
        "content":"You are a helpful assistant. Use the tools when they help. "
                    "Always use the calculate tool for maths."
    }
]

print("type 'quit' to exit the application" )

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ("quit","exit"):
        break
    if not user_input:
        continue
    messages.append({"role":"user", "content":user_input})

    for _ in range(5):
        message = ask(messages)
        messages.append(message)
        tool_calls = message.get("tool_calls")
        if not tool_calls:
            print(f"Bot: {message.get('content','')}\n")
            break
        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            try:
                result = TOOLS[name](**args)
            except Exception as error:
                result = f"Error: {error}"
            print(f"tool {name}({args}) -> {result}")
            messages.append({ "role": "tool", "tool_name":name,
                             "content": result})
    else:
        print("Bot: Sorry, I couldn't finish that in 5 steps.\n")