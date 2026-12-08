"""
An MCP server that offers one tool: a calculator.

Any MCP client (our agent, Claude Desktop, an IDE...) can discover and use it.
Our agent starts it automatically, so you don't need to run it yourself.

Install:  pip install "mcp>=2" requests
"""
import ast
import operator

from mcp.server.mcpserver import MCPServer

server = MCPServer("calculator")

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


@server.tool()
def calculate(expression: str) -> str:
    """Work out a maths expression, for example '23 * 47'."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.operand))
        raise ValueError("Only numbers and + - * / ** are allowed")
    return str(ev(ast.parse(expression, mode="eval").body))


if __name__ == "__main__":
    server.run()  # talks MCP over stdin/stdout
