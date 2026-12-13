import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.output_parsers import StrOutputParser
from langchain_deepseek import ChatDeepSeek
from langchain_core.runnables import RunnableBranch
from langchain_core.prompts import ChatPromptTemplate

if not os.getenv("deepseek_api_key"):
    raise SystemExit("Please set your DeepSeek API key")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

def is_beginner(data:dict) -> bool:
    return data['audience'] == '有经验'

def main() -> None:
    beginner_prompt=ChatPromptTemplate([
        ("system", "用中文和一个生活类比解释前端术语。"),
        ("human", "请解释 {term}。")
    ])
    standard_prompt = ChatPromptTemplate([
        ("system", "用中文说明术语的技术定义，再举一个前端使用场景。"),
        ("human", "请解释 {term}。")
    ])
    branch_chain = RunnableBranch((is_beginner, beginner_prompt), standard_prompt)
    chain = branch_chain | model | StrOutputParser()
    result = chain.invoke({"term": "CORS", "audience": "初学者"})
    print(type(result).__name__)
    print(result)

if __name__ == "__main__":
    main()