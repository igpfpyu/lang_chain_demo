from pathlib import Path
import hashlib
from langchain_community.chat_message_histories import FileChatMessageHistory

STORAGE_DIR = Path("chat_history")

def get_session_history(session_id:str):
    file_name = hashlib.sha256(session_id.encode("utf-8")).hexdigest() + ".json"
    file_path = STORAGE_DIR / file_name
    return FileChatMessageHistory(file_path=str(file_path),ensure_ascii=False)

def main():
    history = get_session_history("device_M001")
    print("重新启动程序后读取的 M001 历史消息：")
    for message in history.messages:
        print(f"{message.type}:{message.content}")


if __name__ == "__main__":
    main()