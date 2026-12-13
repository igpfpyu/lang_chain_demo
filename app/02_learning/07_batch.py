"""
    batch
    适用于同一条链处理多份独立输入。如：要为一页术语表生成解释，可以把整页处理的术语交给batch()，统一控制并发，并拿到按输入顺序排列的结果。
    RunnableParallel 是把同一个份输入交给多条分支，batch 是把多份输入交给同一条链，

"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("Please set DEEPSEEK_API_KEY environment variable")

def main() -> None:
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端导师。请用一句中文解释术语。"),
        ("human", "请解释 {term}。"),
    ])
    chain = prompt | model | StrOutputParser()
    input_list = [
        {"term": "CORS"},
        {"term": "事件冒泡"},
        {"term": "闭包"},
    ]
    explanations = chain.batch(input_list, config={"max_concurrency":2})
    print("输出类型", type(explanations).__name__)
    print("内容：", explanations)
    for inputs, explanation in zip(input_list,explanations):
        print(f"{inputs['term']}:{explanation}")

if __name__ == "__main__":
    main()