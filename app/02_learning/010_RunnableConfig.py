"""
    RunnableConfig = {...} - 运行配置
    run_name：给当前运行一个便于识别的名称
    tags：给运行标上便于筛选的标签
    metadata：记录可序列化的附加信息
    callbacks：注册接收运行事件的处理器
    max_concurrency:批量执行的并发数量
"""
import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

class ShowChainStart(BaseCallbackHandler):
    def on_chain_start(self, serialized, inputs, *, parent_run_id=None, name=None, tags=None, metadata=None, **kwargs) -> None:
        if parent_run_id is not None:
            return
        print("运行名称", name)
        print("运行标签", tags)
        print("运行元数据", metadata)

def main() -> None:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端导师。请用一句中文解释术语。"),
        ("human", "请解释 {term}。")
    ])
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
    chain = prompt | model | StrOutputParser()
    config:RunnableConfig = {
        "run_name":"explain_term",
        "tags":["glossary"],
        "metadata":{"source":"glossary_page", "web":"CORS"},
        "callbacks":[ShowChainStart()]
    }
    explanation = chain.invoke({"term":"CORS"}, config=config)
    print("术语解释", explanation)

if __name__ == "__main__":
    main()