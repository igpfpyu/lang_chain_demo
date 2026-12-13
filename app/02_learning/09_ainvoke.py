"""
    ainvoke - 异步等待模型回复

"""

import asyncio
import os

from dotenv import load_dotenv
load_dotenv()

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

async def show_waiting_hint() -> None:
    await asyncio.sleep(1) # 给事件循环一个切换任务的机会，再打印本地提示
    print("术语助手正在工作，可以同时执行其他异步任务。")

async def main() -> None:
    prompt = ChatPromptTemplate([
        ("system", "你是前端导师。请用一句中文解释术语。"),
        ("human", "请解释 {term}。"),
    ])
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
    chain =prompt | model | StrOutputParser()

    pending = chain.ainvoke({"term":"CORE"})
    print("等待前的类型", type(pending).__name__)

    explanation, _ = await asyncio.gather(pending,show_waiting_hint())

    print("等待后的类型", type(explanation).__name__)
    print("术语解释", explanation)

if __name__ == "__main__":
    asyncio.run(main())