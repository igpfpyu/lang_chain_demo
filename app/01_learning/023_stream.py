"""
    流式输出与实时响应
    - 以流式方式执行Runnable，逐步返回结果
    - chain.stream(input)
    - 返回值：Iterator[Output],即可以逐个获取输出的迭代器
    - 注意：不同Runnable的流式行为不同，对于模型，通常可以逐步得到消息块；但某些中间步骤可能会缓冲结果。

    AIMessageChunk
    - 使用model.stream()时，通常返回的是AIMessageChunk。它是AIMessage的流式消息块形式。

"""
from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
#
# for chunk in model.stream(""):
#     print(chunk.content, end="", flush=True)
#
# print("\n\n回答结束")

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个工业设备维修助手。"),
    ("human", "{question}"),
])
chain = prompt | model | StrOutputParser()

for chunk in chain.stream({"question":"请介绍工业设备轴承的作用。"}):
    print(chunk, end="", flush=True)

print('\n\n回答结束')


