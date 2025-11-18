import os
from langchain_openai import ChatOpenAI

model_name = os.getenv("OPENAI_MODEL", "gpt-5")
model = ChatOpenAI(model=model_name, temperature=0)