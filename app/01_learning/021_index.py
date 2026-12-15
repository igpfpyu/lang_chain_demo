import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import trim_messages, AIMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")


def limit_history(data:dict) -> dict:
    messages=data['history']
    trimmed = trim_messages(
        messages=messages,
        max_tokens=1000,
        token_counter="approximate",
        strategy="last",
        start_on="human",
        include_system=True
    )
    return {**data, "history":trimmed}

prompt= ChatPromptTemplate([
    ("system", ""),
    ("human", "123")
])
model = ChatDeepSeek(model="deepseek-flash", temperature=0.3,extra_body={"thinking":{"type":"disabled"}})
datas = {
    "question":"设备为什么振动",
    "history":[
        HumanMessage(content="设备出现异常振动"),
        AIMessage(content="可能与轴承有关")
    ]
}
chain = RunnableLambda(limit_history) | prompt | model
result = chain.invoke(datas)
print(result)