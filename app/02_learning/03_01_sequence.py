"""
    用LCEL组合成Prompt、模型与解析器
    prompt | model 会创建一个按顺序执行的对象。
    LCEL(LangChain Expression Language)
    核心概念：渲染prompt、取出消息、调用模型，再回复对象读取正文，让这些步骤声明为一条可调用的链
    chain = prompt | model | StrOutputParser()
    StrOutputParser():从本例的模型回复中提取文本，返回 str。解析在本地执行。
    如果页面还要展示 token 用量，可以让链在 model 处结束，保留消息对象。
"""

import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("缺少 DEEPSEEK_API_KEY，请检查项目根目录的 .env。")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

def main() -> None:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端导师。用中文解释术语，再举一个面向{audience}的前端例子。"),
        ("human", "请解释 {term}。")
    ])
    chain = prompt | model | StrOutputParser()

    explanation = chain.invoke({"audience":"初学者", "term":"CORS"})
    print('输出类型', type(explanation).__name__)
    print(explanation)


if __name__ == "__main__":
    main()