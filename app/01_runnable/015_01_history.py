from dotenv import load_dotenv
load_dotenv()

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_deepseek import ChatDeepSeek
from langchain_core.output_parsers import StrOutputParser

model = ChatDeepSeek(
    model="deepseek-flash",
    temperature=0.3,
    extra_body={"thinking":{"type":"disabled"}}
)


store = {}
def get_session_history(session_id):
    if session_id not in store:
        store[session_id]=InMemoryChatMessageHistory()
    return store[session_id]



prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的工业设备故障分析助手。请结合历史对话回答用户问题。"),
    MessagesPlaceholder(variable_name="history"),
    ("human","{question}")
])

chain= prompt | model | StrOutputParser()

history_chain = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)
def main():
    result1 = history_chain.invoke(
        {"question":"M001设备运行时出现异常振动，可能是什么原因？"},
        config={"configurable":{"session_id":"device_M001"}}
    )
    print("第一次回答：")
    print(result1)
    print("-" * 50)

    result2 = history_chain.invoke(
        {"question":"如果是轴承磨损，应该检查哪些部位"},
        config={"configurable": {"session_id": "device_M001"}}
    )
    print("第二次回答：")
    print(result2)
    print("-" * 50)

    # 第三次对话：使用新的会话
    result3 = history_chain.invoke(
        {"question": "刚才那台设备出现了什么问题？"},
        config={"configurable": { "session_id": "device_M002"}},
    )

    print("第三次回答：")
    print(result3)
    print("-" * 50)

    print("M001 历史消息：")

    for message in store["device_M001"].messages:
        print(f"{message.type}: {message.content}")


if __name__ == "__main__":
    main()