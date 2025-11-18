from typing import Dict, List

from agentState import AgentState
from langchain_core.messages import HumanMessage, SystemMessage
from prompts import (
    PLAN_PROMPT,
    RESEARCH_PLAN_PROMPT,
    WRITER_PROMPT,
    REFLECTION_PROMPT,
    RESEARCH_CRITIQUE_PROMPT,
)
from model import generation_model, support_model, record_usage
from queries import Queries
from tavily_client import tavily_client
from langgraph.graph import END, StateGraph

MAX_SNIPPET_CHARS = 450
MAX_CONTENT_ITEMS = 6
PLAN_CACHE: Dict[str, str] = {}
RESEARCH_PLAN_CACHE: Dict[str, List[str]] = {}
CRITIQUE_QUERY_CACHE: Dict[str, List[str]] = {}


def _clean_snippet(raw: str | None) -> str:
    snippet = (raw or "").strip()
    if len(snippet) <= MAX_SNIPPET_CHARS:
        return snippet
    return snippet[:MAX_SNIPPET_CHARS].rstrip() + "..."


def _add_snippet(content: List[str], snippet: str | None) -> None:
    clean = _clean_snippet(snippet)
    if clean and clean not in content:
        content.append(clean)

def plan_node(state: AgentState):
    task = (state.get("task") or "").strip()
    if not task:
        raise ValueError("A task description is required to build a plan.")
    if task in PLAN_CACHE:
        return {"plan": PLAN_CACHE[task]}
    messages = [
        SystemMessage(content=PLAN_PROMPT),
        HumanMessage(content=task),
    ]
    response = support_model.invoke(messages)
    record_usage(response, support_model)
    PLAN_CACHE[task] = response.content
    return {"plan": response.content}

def research_plan_node(state: AgentState):
    task = (state.get("task") or "").strip()
    if task in RESEARCH_PLAN_CACHE:
        queries = RESEARCH_PLAN_CACHE[task]
    else:
        structured_model = support_model.with_structured_output(Queries, include_raw=True)
        result = structured_model.invoke(
            [
                SystemMessage(content=RESEARCH_PLAN_PROMPT),
                HumanMessage(content=task),
            ]
        )
        raw_message = result.get("raw")
        if raw_message:
            record_usage(raw_message, support_model)
        parsed = result.get("parsed")
        queries = list(parsed.queries) if isinstance(parsed, Queries) else []
        RESEARCH_PLAN_CACHE[task] = queries
    content = list(state.get("content") or [])
    for q in queries:
        response = tavily_client.search(query=q, max_results=2)
        for r in response.get("results", []):
            _add_snippet(content, r.get("content"))
            if len(content) >= MAX_CONTENT_ITEMS:
                break
        if len(content) >= MAX_CONTENT_ITEMS:
            break
    return {"content": content}

def generation_node(state: AgentState):
    content = "\n\n".join(state.get("content") or [])
    task = state.get("task") or ""
    plan = state.get("plan") or ""
    user_message = HumanMessage(
        content=f"{task}\n\nHere is my plan:\n\n{plan}"
    )
    messages = [
        SystemMessage(content=WRITER_PROMPT.format(content=content)),
        user_message,
    ]
    response = generation_model.invoke(messages)
    record_usage(response, generation_model)
    return {
        "draft": response.content,
        "revision_number": state.get("revision_number", 1) + 1,
    }


def reflection_node(state: AgentState):
    draft = state.get("draft") or ""
    messages = [
        SystemMessage(content=REFLECTION_PROMPT),
        HumanMessage(content=draft),
    ]
    response = support_model.invoke(messages)
    record_usage(response, support_model)
    return {"critique": response.content}


def research_critique_node(state: AgentState):
    critique = (state.get("critique") or "").strip()
    if not critique:
        return {"content": state.get("content") or []}
    if critique in CRITIQUE_QUERY_CACHE:
        queries = CRITIQUE_QUERY_CACHE[critique]
    else:
        structured_model = support_model.with_structured_output(Queries, include_raw=True)
        result = structured_model.invoke(
            [
                SystemMessage(content=RESEARCH_CRITIQUE_PROMPT),
                HumanMessage(content=critique),
            ]
        )
        raw_message = result.get("raw")
        if raw_message:
            record_usage(raw_message, support_model)
        parsed = result.get("parsed")
        queries = list(parsed.queries) if isinstance(parsed, Queries) else []
        CRITIQUE_QUERY_CACHE[critique] = queries
    content = list(state.get("content") or [])
    for q in queries:
        response = tavily_client.search(query=q, max_results=2)
        for r in response.get("results", []):
            _add_snippet(content, r.get("content"))
            if len(content) >= MAX_CONTENT_ITEMS:
                break
        if len(content) >= MAX_CONTENT_ITEMS:
            break
    return {"content": content}

def should_continue(state):
    revision_number = state.get('revision_number', 1)
    max_revisions = state.get('max_revisions', 1)
    if revision_number > max_revisions:
        return END
    return "reflect"

builder = StateGraph(AgentState)
builder.add_node("planner", plan_node)
builder.add_node("generate", generation_node)
builder.add_node("reflect", reflection_node)
builder.add_node("research_plan", research_plan_node)
builder.add_node("research_critique", research_critique_node)

builder.set_entry_point("planner")

builder.add_conditional_edges(
    "generate",
    should_continue,
    {END: END, "reflect": "reflect"}
)

builder.add_edge("planner", "research_plan")
builder.add_edge("research_plan", "generate")
builder.add_edge("reflect", "research_critique")
builder.add_edge("research_critique", "generate")
