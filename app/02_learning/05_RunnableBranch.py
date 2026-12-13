"""
    RunnableBranch - 按条件选择链
    按顺序检查条件，执行第一条命中的链，所有条件都不满足时，执行最后的默认链。
    (is_beginner, beginner_chain)，是一个二元组，前面是条件函数，后面是条件成立时要执行的链
    is_beginner 返回 True 或 False
"""

import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

def is_beginner(inputs:dict[str, str]) -> bool:
    return inputs.get("audience") == "初学者"


def main() -> None:

    beginner_prompt = ChatPromptTemplate.from_messages([
        ("system", "用中文和一个生活类比解释前端术语。"),
        ("human", "请解释{term}")
    ])
    standard_prompt = ChatPromptTemplate.from_messages([
        ("system", "用中文说明术语的技术定义，再举一个前端使用场景。"),
        ("human", "请解释 {term}。"),
    ])
    model =  ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinks":{"type":"disabled"}})
    branch = RunnableBranch(
        (is_beginner, beginner_prompt),
        standard_prompt
    )
    chain = branch | model | StrOutputParser()
    result = chain.invoke({"term":"CORS", "audience":"初学者"})
    print("输出类型", type(result).__name__)
    print(result)

if __name__ == "__main__":
    main()