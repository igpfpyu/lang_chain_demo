import os
from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("NOT DEEP")

def get_model():
    return ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
