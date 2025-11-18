from dotenv import load_dotenv

load_dotenv()

from builder import builder
from memory import memory
# from IPython.display import Image

graph = builder.compile(checkpointer=memory)

# Image(graph.get_graph().draw_png())

thread = {"configurable": {"thread_id": "1"}}
for s in graph.stream({
    'task': 'Write an essay about the importance of Generative AI and Agentic AI',
    "max_revisions": 2,
    "revision_number": 1
}, thread):
    print(s)