import ast
import math
import operator
import os
import re
import streamlit as st
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

try:
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
except ImportError:
    from langchain.agents import AgentExecutor, create_tool_calling_agent

load_dotenv(override=True)

def get_secret(key: str) -> str:
    """Retrieves secret from Streamlit Cloud secrets first, then local environment."""
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, "")

st.set_page_config(
    page_title="GenAI Math & Reasoning Assistant",
    page_icon="🧮",
    layout="centered",
)

_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "pow": pow,
    "ceil": math.ceil,
    "floor": math.floor,
}

def _safe_eval_ast(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](
            _safe_eval_ast(node.left), _safe_eval_ast(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_safe_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name in _SAFE_FUNCTIONS:
            args = [_safe_eval_ast(arg) for arg in node.args]
            return _SAFE_FUNCTIONS[func_name](*args)
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")

@tool
def calculator(expression: str) -> str:
    """Evaluates arithmetic or percentage expressions deterministically."""
    try:
        cleaned = expression.strip().replace("^", "**")
        cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", cleaned)
        tree = ast.parse(cleaned, mode="eval")
        result = _safe_eval_ast(tree.body)
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(round(result, 6))
    except Exception as exc:
        return f"Calculation Error for '{expression}': {exc}"

@tool
def solve_linear_equation(equation: str, variable: str = "x") -> str:
    """Solves single-variable linear algebraic equations of the form 'LHS = RHS'."""
    try:
        if "=" not in equation:
            return "Algebra Error: Equation must contain '='."
        lhs_str, rhs_str = equation.split("=", 1)
        pattern = rf"(\d)\s*({re.escape(variable)})"
        lhs_str = re.sub(pattern, r"\1*\2", lhs_str.strip())
        rhs_str = re.sub(pattern, r"\1*\2", rhs_str.strip())

        def eval_at(val: float) -> float:
            expr = f"({lhs_str}) - ({rhs_str})"
            expr_sub = re.sub(rf"\b{re.escape(variable)}\b", f"({val})", expr)
            tree = ast.parse(expr_sub, mode="eval")
            return float(_safe_eval_ast(tree.body))

        f0 = eval_at(0.0)
        f1 = eval_at(1.0)
        slope = f1 - f0
        if abs(slope) < 1e-12:
            return "No unique linear solution (coefficient of variable is 0)."
        solution = -f0 / slope
        formatted = int(solution) if solution.is_integer() else round(solution, 6)
        return f"{variable} = {formatted}"
    except Exception as exc:
        return f"Algebra Error for '{equation}': {exc}"

def build_agent(api_key: str) -> AgentExecutor:
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=api_key,
        temperature=0.0,
        max_tokens=1024,
    )
    tools = [calculator, solve_linear_equation]
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert Step-by-Step Math Problem Solver Assistant. "
            "Use `chat_history` to preserve context across follow-up turns. "
            "Always call `calculator` or `solve_linear_equation` for exact math."
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        return_intermediate_steps=True,
        max_iterations=8,
        handle_parsing_errors=True,
    )

st.title("🧮 Cloud-Deployed GenAI Math Solver")
st.caption("Deployed on Streamlit Community Cloud • Powered by LangChain & Groq")

groq_api_key = get_secret("GROQ_API_KEY")

with st.sidebar:
    st.header("Deployment Configuration")
    if not groq_api_key:
        groq_api_key = st.text_input("Enter GROQ_API_KEY", type="password")
    else:
        st.success("API Key Loaded via Cloud Secrets")

    if st.button("Reset Session", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Welcome! Enter an arithmetic, percentage, or algebra problem below.",
        }
    ]
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_prompt = st.chat_input("Ask a math word problem or follow-up question...")

if user_prompt:
    if not groq_api_key:
        st.error("Please configure `GROQ_API_KEY` in Streamlit Secrets or the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    agent_executor = build_agent(groq_api_key)
    with st.chat_message("assistant"):
        with st.spinner("Computing step-by-step..."):
            result = agent_executor.invoke({
                "input": user_prompt,
                "chat_history": st.session_state.chat_history,
            })
        reply = result["output"].strip()
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.session_state.chat_history.extend([
        HumanMessage(content=user_prompt),
        AIMessage(content=reply),
    ])