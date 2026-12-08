"""
Our agent, now getting its tools from an MCP server instead of writing them itself.

    1. Start the MCP server and connect to it
    2. Ask it which tools it has (list_tools)
    3. Give those tools to gemma4:e2b, exactly like before
    4. When the model asks for a tool, forward the call to the server (call_tool)

Needs Ollama with gemma4:e2b, and:  pip install "mcp>=2" requests
Run:  python mcp_agent.py
Try:  What's 23 * 47, and is it bigger than 1000?
"""
import asyncio
import sys
from pathlib import Path

import requests
from mcp import Client, StdioServerParameters

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "gemma4:e2b"
SERVER = StdioServerParameters(
    command=sys.executable,
    args=[str(Path(__file__).with_name("mcp_server.py"))],
)


def ask(messages, tools):
    response = requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "messages": messages, "tools": tools, "stream": False},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["message"]


async def main():
    async with Client(SERVER) as mcp:                       # 1. connect
        listed = await mcp.list_tools()                     # 2. discover tools
        tools = [{
            "type": "function",
            "function": {"name": t.name, "description": t.description,
                         "parameters": t.input_schema},
        } for t in listed.tools]
        print("Tools from MCP server:", [t.name for t in listed.tools])
        print("Type 'quit' to stop.\n")

        messages = [{"role": "system", "content":
                     "You are a helpful assistant. Always use the calculate tool for maths."}]
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ("quit", "exit"):
                break
            if not user_input:
                continue
            messages.append({"role": "user", "content": user_input})

            for _ in range(5):
                message = ask(messages, tools)              # 3. model sees MCP tools
                messages.append(message)
                if not message.get("tool_calls"):
                    print(f"Bot: {message.get('content', '')}\n")
                    break
                for call in message["tool_calls"]:
                    name = call["function"]["name"]
                    args = call["function"].get("arguments") or {}
                    result = await mcp.call_tool(name, args)  # 4. forward to server
                    text = "".join(c.text for c in result.content if c.type == "text")
                    print(f"  [mcp] {name}({args}) -> {text}")
                    messages.append({"role": "tool", "tool_name": name, "content": text})
            else:
                print("Bot: Sorry, I couldn't finish that in 5 steps.\n")


if __name__ == "__main__":
    asyncio.run(main())
