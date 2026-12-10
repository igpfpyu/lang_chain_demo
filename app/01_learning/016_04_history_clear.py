""" 清空指定会话的历史记录 """
import hashlib
from pathlib import Path

from langchain_community.chat_message_histories import FileChatMessageHistory

STORAGE_DIR = Path("chat_history")

STORAGE_DIR.mkdir(parents=True, exist_ok=True)

def get_session_history(session_id:str):
    file_name = hashlib.sha256(session_id.encode("utf-8")).hexdigest() + ".json"
    file_path = STORAGE_DIR / file_name
    return FileChatMessageHistory(file_path=str(file_path), ensure_ascii=False)

def main():
    history = get_session_history("device_M001")
    print("清空前消息数量：", len(history.messages))
    history.clear()
    print("清空后消息数量：", len(history.messages))


if __name__ == "__main__":
    main()