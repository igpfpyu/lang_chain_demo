import hashlib
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

STORAGE_DIR = Path("chat_history")
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
def get_session_history(session_id:str):
    file_name=hashlib.sha256(session_id.encode("utf-8")).hexdigest() + ".json"
    file_path = STORAGE_DIR / file_name

    return FileChatMessageHistory(file_path=str(file_path), ensure_ascii=False)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的工业设备故障分析助手，请结合历史对话回答问题。"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])
chain = prompt | model | StrOutputParser()

history_chain = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)
def main():
    result = history_chain.invoke(
        {"question":"根据之前的讨论，M001设备异常振动最初提到了哪些可能原因？"},
        config={"configurable":{"session_id":"device_M001"}}
    )
    print("恢复历史后的 DeepSeek 回答：")
    print(result)

if __name__ == "__main__":
    main()