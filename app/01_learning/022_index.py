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
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()


if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("Please set DEEPSEEK_API_KEY environment variable")

#项目根目录
BASE_DIR = Path(__file__).resolve().parents[1]

# 历史记录目录
STORAGE_DIR = BASE_DIR.parent.parent / "chat_history"