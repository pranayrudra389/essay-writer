# Essay Writer Agent

Essay Writer Agent is a LangGraph-powered workflow that researches a topic, produces a detailed outline, drafts an essay, and optionally revises it based on automated critique. It uses OpenAI chat models for reasoning/writing, Tavily for retrieval, and records exact token consumption per run so you can keep a close eye on costs.

## Features
- **Multi-step LangGraph** – planner, researcher, writer, critic, and revision loops coordinated through an `AgentState` graph.
- **Dual-model strategy** – premium model for drafting and a cheaper support model for planning, research, and critique.
- **Web-aware content** – Tavily-powered search with snippet truncation and deduplication keeps prompts lean.
- **Caching & reuse** – memoized plans and query suggestions avoid redundant API calls when rerunning the same task.
- **Token tracking** – `track_usage()` wraps the graph execution and prints per-call token counts plus totals.
- **Configurable prompts** – succinct prompt templates encourage <600-word essays and tight research queries.

## Requirements
- Python 3.10+
- OpenAI API access
- Tavily API key

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment Variables
Create a `.env` file (or export variables) with at least:

| Variable | Description | Default |
| --- | --- | --- |
| `OPENAI_API_KEY` | OpenAI API key | — |
| `OPENAI_MODEL` | Model for drafting | `gpt-4o` |
| `OPENAI_SUPPORT_MODEL` | Model for planning/research/critique (falls back to `OPENAI_BUDGET_MODEL`) | `gpt-4o-mini` |
| `OPENAI_TEMPERATURE` | Shared temperature for all models | `0` |
| `TAVILY_API_KEY` | Tavily API key for search | — |
| `ESSAY_TASK` | Default essay prompt shown in the demo runner | Built-in sample |
| `MAX_REVISIONS` | Number of reflection loops per run | `1` |

You can also set `MAX_CONTENT_ITEMS`, `MAX_SNIPPET_CHARS`, or tweak the prompt templates in `prompts.py` to further tune cost vs. quality.

## Running the Agent

```bash
source .venv/bin/activate
python app.py
```

The script compiles the LangGraph, streams intermediate node outputs (plan, research content, drafts, critiques), and prints token usage totals at the end:

```
{'planner': {...}}
{'research_plan': {...}}
{'generate': {...}}
...
Token usage — prompt: 5234, completion: 1821, total: 7055
Per-call breakdown:
  gpt-4o: prompt=..., completion=...
  gpt-4o-mini: prompt=..., completion=...
```

Adjust `ESSAY_TASK` or pass alternative state values in `app.py` if you want to batch multiple topics or experiment with different revision counts.

## Project Structure
- `app.py` – CLI runner that loads environment variables, compiles the graph, and wraps execution with usage tracking.
- `builder.py` – defines the LangGraph nodes, caching layers, and Tavily integration.
- `model.py` – configures OpenAI clients and exposes the `track_usage` context manager.
- `prompts.py` – compact prompt templates used by each node.
- `memory.py` – LangGraph SqliteSaver checkpoint (in-memory by default).
- `agentState.py` – `TypedDict` representing shared state across nodes.
- `tavily_client.py` – Tavily client helper.

## Customization Tips
- Swap models in `.env` to experiment with different budget/performance trade-offs.
- Update `WRITER_PROMPT` or `REFLECTION_PROMPT` to target other writing styles or quality bars.
- Extend the graph with additional nodes (e.g., fact-checking, citation generation) while reusing the token-tracking utility to stay within budget.

## License

This project is distributed under the MIT License. See `LICENSE` (if present) or add one before distributing.
