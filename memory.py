from langgraph.checkpoint.sqlite import SqliteSaver
import atexit

# enter the context manager to get the actual saver instance
_ctx = SqliteSaver.from_conn_string(":memory:")
memory = _ctx.__enter__()

# ensure the context is properly closed when the process exits
atexit.register(lambda: _ctx.__exit__(None, None, None))
