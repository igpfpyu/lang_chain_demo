"""
    FileChatMessageHistory - 基于本地文件的聊天历史记录存储方式
    解决的问题：如何让AI记住之前的聊天内容，并且在程序关闭、重新启动后，仍然能够读取之前的聊天记录
"""
import hashlib
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()
from langchain_deepseek import ChatDeepSeek
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser


model = ChatDeepSeek(
    model="deepseek-flash",
    temperature=0.3,
    extra_body={"thinking":{"type":"disabled"}}
)

STORAGE_DIR = Path("chat_history") #创建一个目录路径对象
STORAGE_DIR.mkdir(parents=True, exist_ok=True) # 创建目录：父目录不存在时一并创建，目录已经存在时不报错。


def get_session_history(session_id:str):
    file_name = hashlib.sha256(session_id.encode("utf-8")).hexdigest() +".json"
    file_path = STORAGE_DIR / file_name
    # file_path 指定历史消息保存在哪个文件
    # ensure_ascii 控制 JSON 中中文字符是否转义
    return FileChatMessageHistory(file_path=str(file_path), ensure_ascii=False)

prompt = ChatPromptTemplate([
    ("system", "你是一个专业的工业设备故障分析助手。请结合历史对话回答用户问题。我是练习代码使用，每次回答限制在十个字符。"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

chain = prompt | model | StrOutputParser()

history_chain = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)


def main():
    input_data={"question":"M001设备运行时出现异常振动，可能是什么原因？"}
    result1 = history_chain.invoke(input_data, config={"configurable":{"session_id":"device_M001"}})
    print("第一次回答：")
    print(result1)
    print("-" * 50)

    input_data2={"question":"如果是轴承磨损，应该检查哪些部位？"}
    result2 = history_chain.invoke(input_data2, config={"configurable":{"session_id":"device_M001"}})
    print("第二次回答：")
    print(result2)
    print("-" * 50)

    input_data3={"question":"刚才那台设备出现了什么问题？"}
    result3=history_chain.invoke(input_data3, config={"configurable":{"session_id":"device_M002"}})
    print("第三次回答：")
    print(result3)
    print("-" * 50)

    # 重新获取 M001 的历史记录
    history = get_session_history("device_M001")
    print('M001 历史消息：')
    for message in history.messages:
        print(f"{message.type}:{message.content}")

if __name__ == "__main__":
    main()