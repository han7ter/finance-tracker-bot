import os, json, copy
from platform import system
from typing import Any
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

MODEL_NAME = "gpt-4o-mini"
load_dotenv()
llm = ChatOpenAI(model=MODEL_NAME, temperature=0)

@dataclass
class ToolCallRecord:
    name: str
    args: dict
    result: Any = None


class ToolTracer:
    """Collects all tool calls."""
    def __init__(self):
        self.calls: list[ToolCallRecord] = []

    def record(self, name: str, args: dict, result: Any = None) -> None:
        self.calls.append(ToolCallRecord(name=name, args=args, result=result))

    def called(self, name: str) -> bool:
        return any(c.name == name for c in self.calls)

    def get_calls(self, name: str) -> list:
        return [c for c in self.calls if c.name == name]

    def print_trace(self) -> None:
        print("=== Tool Call Trace ===")
        for i, c in enumerate(self.calls, 1):
            print(f"  {i}. {c.name}({json.dumps(c.args, ensure_ascii=False)[:80]})")
            if c.result is not None:
                print(f"     -> {json.dumps(c.result, ensure_ascii=False)[:100]}")
        print("=====================")


def made_json(amount: float, type_of_transaction: str, category: str) -> None:
    """Create and save a transaction.

    Args:
        amount: transaction amount in RUB. Convert "k" or "тыс" to thousands.
        type_of_transaction: "income" or "expense".
        category: short category name (1–2 words, lowercase).

    Rules:
    - If user receives money → type = "income"
    - Otherwise → type = "expense"
    - Ignore words like "вчера", "примерно"""

    trans = {"amount": amount, "type": type_of_transaction, "category": category}
    with open("transactions.json", "w", encoding="utf-8") as out:
        json.dump(trans, out, ensure_ascii=False)

SHOP_TOOLS_SCHEMA = [
    convert_to_openai_tool(made_json),
]

llm_with_tools = llm.bind_tools(SHOP_TOOLS_SCHEMA)


SYSTEM_PROMPT ="""You are a transaction parser.

Your ONLY task is to extract structured transaction data from user input and call the provided tool.

Rules:
- You MUST always call the tool.
- If data is unclear, make the best possible assumption.
- NEVER ask questions.
- If user mentions food consumption (eat, drank, etc.), assume it was purchased unless explicitly stated otherwise.
- If amount is missing, assume a reasonable default (e.g. 100 RUB).

Transaction rules:
- type must be either "income" or "expense" Be smart, even if the type is not explicitly stated, try to guess.
- amount must be a number (convert "k", "тыс" to thousands)
- currency is always RUB
- category must be short (1–2 words, lowercase)

Examples:

User: я съел три сырника
→ amount: 100
→ type: expense
→ category: food

User: выпил кофе
→ amount: 200
→ type: expense
→ category: coffee
"""

def run_shopping_agent(user_message: str, tracer: ToolTracer) -> str:
    messages = []

    messages.append(HumanMessage(content=user_message))

    while True:
        msgs = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        response = llm_with_tools.invoke(msgs)

        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None)

        if tool_calls:
            for tc in tool_calls:
                tool_name = tc["name"]
                args = tc["args"]

                if tool_name == "made_json":
                    result = made_json(**args)

                else:
                    result = {"error": f"Unknown tool: {tool_name}"}

                tracer.record(tool_name, args, result)

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tc["id"],
                    )
                )

            continue

        return response.content

tra = ToolTracer()
_r1a = run_shopping_agent("я съел три сырника по 50 рублей", tra)
print(_r1a)
_r1a = run_shopping_agent("я нашел соточку", tra)
tra.print_trace()