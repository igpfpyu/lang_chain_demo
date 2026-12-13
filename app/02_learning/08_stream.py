"""
    stream - 逐段显示模型回复
    让调用方在整条回复生成完之前就能消费已有内容。术语解释较长时，终端或聊天界面可以边收到边显示。

"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")


def main() -> None:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端导师。用中文解释术语，再举一个前端使用场景。"),
        ("human", "请二句解释 {term}。"),
    ])
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
    chain = prompt | model | StrOutputParser()
    chunks:list[str] =[]
    for chunk in chain.stream({"term":"CORS"}):
        if chunk:
            chunks.append(chunk)
            print(chunk, end="", flush=True)

    print()
    full_text= "".join(chunks)
    print(f"共收到 {len(chunks)} 个非空文本块，正文共 {len(full_text)} 个字符。")


if __name__ == "__main__":
    main()