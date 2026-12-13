import os
from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

def normalize_term(data:dict) -> str:
    return data['term'].strip()

def reply_style(data:dict) -> str:
    if data['audience'] == "初学者":
        return "用一句生活类比"
    else:
        return "给一个代码使用场景"

def main() -> None:
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
    normalize = RunnableLambda(normalize_term)
    reply =  RunnableLambda(reply_style)
    prepare = RunnablePassthrough.assign(normalized_term=normalize, reply_style=reply)
    inputs = {"term":"事件冒泡", "audience":"刚学 DOM 的开发者"}
    print("输入准备结果", prepare.invoke(inputs))
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端导师。面向{audience}，用中文解释术语。补充说明时请{reply_style}。"),
        ("human", "请解释 {normalized_term}。一句话回复"),
    ])
    chain = prepare | prompt | model | StrOutputParser()

    explanation = chain.invoke(inputs)
    print('result:', explanation)

if __name__ == '__main__':
    main()