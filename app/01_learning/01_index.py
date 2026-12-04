from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate


def main():
    load_dotenv()
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一名工业领域专家，请用通俗易懂的语言回答问题。"),
        ("human", "请解释以下概念：{topic}")
    ])

    model =ChatDeepSeek(model="deepseek-flash", temperature=0.3)

    # 创建字符串输入解析器
    output_parser = StrOutputParser()
    chain = prompt | model | output_parser

    response = chain.invoke({"topic":"工业物联网"})

    print("AI 回答：")
    print(response)


if __name__ == "__main__":
    main()