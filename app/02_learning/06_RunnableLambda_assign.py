"""
    RunnableLambda -  让普通 Python 函数成为链中的一个步骤。接收上一步的输出，并把函数的返回值交给下一步。

    RunnablPassThrough.assign() - 在保留输入字典字段的同时，把计算结果写入指定字段。
    处理规则和模型调用可以留在同一条链中，调用方传一次原始输入即可。

"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")


def normalize_term(inputs:dict[str, str]) -> str:
    return inputs['term'].strip()


def main() -> None:
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

    normalize = RunnableLambda(normalize_term)
    prepare = RunnablePassthrough.assign(normalized_term = normalize)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端导师。面向{audience}，用中文解释术语并举一个例子。"),
        ("human", "请解释 {normalized_term}。回复一句话就可以"),
    ])

    chain =prepare | prompt | model | StrOutputParser()

    inputs = {"term": "  CORS  ", "audience": "初学者"}
    print('输入准备结果:', prepare.invoke(inputs))

    explanation = chain.invoke(inputs)
    print("术语解释：", explanation)


if __name__ == "__main__":
    main()