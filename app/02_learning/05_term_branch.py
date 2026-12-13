import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.output_parsers import StrOutputParser
from langchain_deepseek import ChatDeepSeek
from langchain_core.runnables import RunnableBranch
from langchain_core.prompts import ChatPromptTemplate

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("Please set your DeepSeek API key")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

def is_beginner(data:dict) -> bool:
    return data['audience'] == '有经验'
def is_interviewer(data:dict) -> bool:
    return data['audience'] == '面试者'
def main() -> None:
    beginner_prompt=ChatPromptTemplate([
        ("system", "用中文和一个生活类比解释前端术语。"),
        ("human", "请解释 {term}。一句话回复")
    ])
    standard_prompt = ChatPromptTemplate([
        ("system", "用中文说明术语的技术定义，再举一个前端使用场景。"),
        ("human", "请解释 {term}。一句话回复")
    ])
    interviewer_prompt = ChatPromptTemplate([
        ("system", "用中文说明术语的技术定义，再举一个前端使用场景。"),
        ("human", "请解释 {term}。一句话回复")
    ])
    branch_chain = RunnableBranch((is_beginner, beginner_prompt), (is_interviewer, interviewer_prompt), standard_prompt)
    chain = branch_chain | model | StrOutputParser()
    result = chain.invoke({"term": "事件冒泡", "audience": "面试者"})
    print(type(result).__name__)
    print(result)

if __name__ == "__main__":
    main()