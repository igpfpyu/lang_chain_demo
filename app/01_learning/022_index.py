"""
    RunnableWithMessageHistory 和 trim_messages()组合
    - 完整历史消息继续持久化保存
    - 每次调用模型前，自动裁剪历史消息
    - 模型只接收裁剪后的历史
    - 新的用户消息和 AI 回复继续保存到完整历史中
    参数：
    - history_messages_key - 指定历史消息在输入字典中的键名，供内部 Runnable 使用
    - input_messages_key - 指定当前用户输入消息的输入字典中的键名

"""
import os
import hashlib
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
from langchain_core.messages import trim_messages
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_deepseek import ChatDeepSeek
from langchain_community.chat_message_histories import FileChatMessageHistory



if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("Please set DEEPSEEK_API_KEY environment variable")

#项目根目录 这里测试时路径地址不对
# BASE_DIR = Path(__file__).resolve().parents[1]
# STORAGE_DIR = BASE_DIR.parent.parent / "chat_history"
# print('STORAGE_DIR', STORAGE_DIR)

# 历史记录目录
STORAGE_DIR = Path("chat_history") #创建一个目录路径对象
STORAGE_DIR.mkdir(parents=True, exist_ok=True) # 创建目录：父目录不存在时一并创建，目录已经存在时不报错。


def limit_history(data:dict) -> dict:
    messages = data["history"]
    trimmed = trim_messages(messages=messages, max_tokens=1000, token_counter="approximate", strategy="last", start_on="human", include_system=False)
    print(f"裁剪前历史消息数量：{len(messages)}")
    print(f"裁剪后历史消息数量：{len(trimmed)}")
    return {**data,  "history":trimmed}

def get_session_history(session_id:str) -> FileChatMessageHistory:
    file_name = hashlib.sha256(session_id.encode("utf-8")).hexdigest() + ".json"
    file_path = STORAGE_DIR / file_name
    return FileChatMessageHistory(file_path= str(file_path), ensure_ascii=False)

prompt = ChatPromptTemplate([
    ("system", "你是一个工业设备维修助手。请根据已有对话回答，不要编造未提供的信息。"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])
model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
chain = RunnableLambda(limit_history) | prompt | model
chat_chain = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)
def main() -> None:
    session_id = "M001"
    question=input("请输入问题：")
    response = chat_chain.invoke({"question":question}, config={"configurable":{"session_id":session_id}})

    print("\nDeepSeek 回答：")
    print(response.content)

    # 查看完整持久化历史
    history = get_session_history(session_id)

    print(f"\n持久化历史消息数量：{len(history.messages)}")

if __name__ == "__main__":
    main()