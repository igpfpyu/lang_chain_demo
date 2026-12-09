"""
    RunnableWithMessageHistory - 对话历史管理
    是 LangChain Core 提供的一个 Runnable 包装类
    - 保存用户与模型之间的消息
    - 在后续调用时读取之前的消息
    - 根据会话ID区分不同用户或不同会话
    - 将历史消息传递给模型，让模型获得上下文

    通常用于聊天机器人、多轮问答、设备故障连续分析等场景
    常见初始化形式：
    RunnableWithMessageHistory(
        runnable,                       被包装的执行链
        get_session_history,            根据会话 ID 获取历史记录
        input_messages_key=None,        指定当前用户消息所在的字典键
        output_messages_key=None,       指定模型回复所在的字典键
        history_messages_key=None       指定历史消息注入的字典键
        history_factory_config=None     自定义历史记录工厂的配置参数
    )
    inspect
"""

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import HumanMessage

store = {}

def get_session_history(session_id:str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory() #在内存中保存聊天消息
    return store[session_id]

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个工业设备故障分析助手。"),
    MessagesPlaceholder(variable_name="history"), #在 Prompt 中预留一个位置，用于接收历史消息。
    ("human", "{question}")
])

def generate_answer(prompt_value) -> str:
    messages = prompt_value.messages
    human_messages=[message for message in messages if isinstance(message, HumanMessage)]
    current_question = human_messages[-1].content
    if len(human_messages) > 1:
        previous_question = human_messages[-2].content
        return (
            f"你当前的问题是：{current_question}。" 
            f"你还记得你之前问过：{previous_question}。"
        )
    return f"收到你的问题：{current_question}。 这是本次会话的第一条问题"


chain= prompt | RunnableLambda(generate_answer)

history_chain=RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)

def main():

    result1 =history_chain.invoke(
        {"question":"M001 设备运行时出现异常振动，可能是什么原因？"},
        config={"configurable":{"session_id":"device_M001"}}
    )

    print(f"第一次对话：{result1}")
    print("-" * 50)

    result2 = history_chain.invoke(
        {"question":"那你应该优化检查什么"},
        config={"configurable":{"session_id":"device_M001"}}
    )
    print(f"第二次对话：{result2}")
    print("-" * 50)

    result3 = history_chain.invoke(
        {"question":"设备运行时出现异常振动，可能是什么原因？"},
        config={"configurable":{"session_id":"device_M002"}}
    )

    print(f"第三次对话：{result3}")
    print("-" * 50)

    result4 = history_chain.invoke(
        {"question": "刚才提到的轴承磨损，应该检查哪些部位？"},
        config={"configurable": {"session_id": "device_M001"}}
    )

    print(f"第四次对话：{result4}")
    print("-" * 50)

    result5 = history_chain.invoke(
        {"question": "刚才提到的轴承磨损，应该检查哪些部位？"},
        config={"configurable": {"session_id": "device_M003"}}
    )

    print(f"第五次对话：{result5}")
    print("-" * 50)

    # 查看 M001 会话保存的消息
    print("M001 历史消息：")

    for message in store["device_M001"].messages:
        print(f"{message.type}:{message.content}")

if __name__ == "__main__":
    main()