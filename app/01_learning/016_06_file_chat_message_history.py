""" 把历史消息窗口接入 RunnableWithMessageHistory """
import os
import hashlib

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
from langchain_deepseek import ChatDeepSeek
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory, RunnableLambda

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError("未找到 DEEPSEEK_API_KEY，请检查 .env 文件")

STORAGE_DIR = Path("chat_history")
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

def get_session_history(session_id:str):
    # 使用 SHA256 生成文件名，避免直接使用 session_id 拼接路径
    file_name = hashlib.sha256(session_id.encode("utf-8")).hexdigest() + ".json"
    file_path = STORAGE_DIR / file_name
    return FileChatMessageHistory(file_path=str(file_path), ensure_ascii=False)

def limit_history(data:dict) -> dict:
    history = data['history']
    # 只保留最近10条消息
    recent_history = history[-10:]
    print(f"完整历史消息数量：{len(history)}")
    print(f"本次传递给模型的消息数量：{len(recent_history)}")
    # 返回原始数据，并替换本次调用使用的历史消息
    return {**data, "history":recent_history}

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "你是工业设备故障分析助手。"
        "请结合当前问题和历史对话回答。"
        "如果历史记录没有提供相关事实，请明确说明未知，不要编造。"
    ),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

chain = RunnableLambda(limit_history) | prompt | model | StrOutputParser()

chat_chain = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)
def main():
    session_id = "device_M001_window_demo"

    history = get_session_history(session_id)
    if len(history.messages) == 0:
        history.add_messages([
            HumanMessage(content="设备最近出现异常振动。"),
            AIMessage(content="需要检查轴承、转子和设备基础。"),
            HumanMessage(content="轴承温度是否正常？"),
            AIMessage(content="目前没有提供轴承温度数据。"),
            HumanMessage(content="设备是否出现过异响？"),
            AIMessage(content="历史记录中没有提到异响。"),
            HumanMessage(content="是否检查过联轴器？"),
            AIMessage(content="目前没有联轴器检查记录。"),
            HumanMessage(content="设备运行是否稳定？"),
            AIMessage(content="已知设备出现过异常振动。"),
            HumanMessage(content="是否有维修记录？"),
            AIMessage(content="目前没有提供维修记录。")
        ])
    print(f"调用前持久化历史消息数量：{len(history.messages)}")

    result = chat_chain.invoke(
        {"question":"请总结此前记录中提到的设备异常现象。"},
        config={"configurable":{"session_id":session_id}}
    )
    print("\nDeepSeek 回答：")
    print(result)

    print("\n调用后持久化历史消息数量：")
    print(len(history.messages))


if __name__ == "__main__":
    main()