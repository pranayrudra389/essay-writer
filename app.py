import os

from dotenv import load_dotenv

load_dotenv()

from builder import builder  # noqa: E402
from memory import memory  # noqa: E402
from model import track_usage  # noqa: E402

graph = builder.compile(checkpointer=memory)

DEFAULT_TASK = os.getenv(
    "ESSAY_TASK",
    "What is the difference between langchain and langgraph?",
)
DEFAULT_MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "1"))


def run():
    thread = {"configurable": {"thread_id": "1"}}
    initial_state = {
        "task": DEFAULT_TASK,
        "max_revisions": DEFAULT_MAX_REVISIONS,
        "revision_number": 1,
    }
    with track_usage() as usage:
        for state_update in graph.stream(initial_state, thread):
            print(state_update)
    print(
        f"Token usage — prompt: {usage.prompt_tokens}, "
        f"completion: {usage.completion_tokens}, total: {usage.total_tokens}"
    )
    if usage.calls:
        print("Per-call breakdown:")
        for call in usage.calls:
            print(
                f"  {call.model}: prompt={call.prompt_tokens}, "
                f"completion={call.completion_tokens}, total={call.total_tokens}"
            )


if __name__ == "__main__":
    run()
