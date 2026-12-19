"""
    整合增量摘要与文件持久化
    这一步把之前学过的功能串起来：
    - FileChatMessageHistory：保存完整聊天历史。
    - load_summary()：读取摘要文件。
    - update_summary()：合并旧摘要和新增消息。
    - save_summary()：保存最新摘要和摘要进度。
    - process_new_messages()：协调整个增量摘要流程。
"""

import os
import json
import hashlib
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek
from langchain_community.chat_message_histories import FileChatMessageHistory

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("Please set DEEPSEEK_API_KEY env variable")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
HISTORY_DIR = Path("chat_history")
SUMMARY_DIR = Path("chat_summary")
HISTORY_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
def get_session_history(session_id:str):
    file_name = hashlib.sha256(session_id.encode("utf-8")).hexdigest() + ".json"
    file_path = HISTORY_DIR / file_name
    return FileChatMessageHistory(file_path=str(file_path), ensure_ascii=False)

# ---------- 获取摘要文件路径 ----------
def get_summary_path(session_id:str):
    file_name = hashlib.sha256(session_id.encode("utf-8")).hexdigest() + ".json"
    return SUMMARY_DIR / file_name

# ---------- 读取摘要 ----------
def load_summary(session_id:str) -> dict:
    file_path = get_summary_path(session_id)
    if not file_path.exists():
        return {"summary":"", "summarized_count":0}

    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)

# ---------- 生成初始摘要 ----------
def generate_summary(old_messages:list) -> str:
    if not old_messages:
        return "暂无历史记录"
    messages_text = "\n".join(f"{message.type}:{message.content}" for message in old_messages)

    prompt = f"""
        请根据以下历史对话生成摘要。
        要求：
        1. 保留设备编号、故障名称和故障现象。
        2. 保留测量数据及单位。
        3. 区分处理建议和实际维修记录。
        4. 未提供的信息明确标记为未提供。
        5. 不得推测或编造信息。
        
        历史对话：
        {messages_text}
        
        请按照以下格式输出：
        设备编号：
        故障名称：
        故障情况：
        测量数据：
        处理建议：
        维修记录：
        未提供的信息：
    """
    response = model.invoke(prompt)

    return str(response.content)
# ---------- 更新已有摘要 ----------

def update_summary(old_summary:str, new_messages:list) -> str:
    if not new_messages:
        return old_summary
    messages_text = "\n".join(f"{message.tye}:{message.content}" for message in new_messages)
    prompt =f"""
        请将旧摘要与新增对话合并成一份完整摘要。
        要求：
        1. 保留已有的有效信息。
        2. 将新增信息补充到对应项目。
        3. 如果新增信息修正了旧信息，以明确的新信息为准。
        4. 区分处理建议和实际维修记录。
        5. 未提供的信息标记为未提供。
        6. 不得推测或编造信息。
        
        旧摘要：
        {old_summary}
        
        新增对话：
        {messages_text}
        
        按照以下格式输出：
        设备编号：
        故障名称：
        故障情况：
        测量数据：
        处理建议：
        维修记录：
        未提供的信息：
    """
    response = model.invoke(prompt)
    return str(response.content)

def save_summary(session_id:str, summary:str, summarized_count:int):
    file_path=get_summary_path(session_id)
    data = {
        "summary":summary,
        "summarized_count":summarized_count
    }
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

# ---------- 增量摘要处理 ----------
def process_new_messages(history:list, session_id:str, recent_count:int=20):
    if recent_count <= 0:
        raise ValueError("recent_count 必须大于0")
    data = load_summary(session_id)
    old_summary = data['summary']
    summarized_count = data['summarized_count']
    # 计算可以纳入摘要的消息边界
    eligible_count = max(0, (len(history) - recent_count))
    # 检查摘要进度是否合理
    if summarized_count < 0 or summarized_count > eligible_count:
        raise ValueError("摘要计数与当前历史记录不一致！")
    # 找出尚未摘要的旧消息
    new_messages = history[summarized_count:eligible_count]
    if not new_messages:
        return old_summary
    if not old_summary:
        new_summary = generate_summary(new_messages)
    else:
        new_summary = update_summary(old_summary, new_messages)

    save_summary(session_id, new_summary, eligible_count)
    return new_summary

def main() -> None:
    session_id = "M001"
    # 读取完整聊天历史
    history=get_session_history(session_id)

    print("当前工作目录：", Path.cwd())
    print("历史目录：", HISTORY_DIR.resolve())
    print("历史目录是否存在：", HISTORY_DIR.exists())
    print("历史消息数量：", len(history.messages))
    print("历史文件列表：", list(HISTORY_DIR.glob("*.json")))
    # 执行增量摘要
    summary = process_new_messages(history=history.messages, session_id=session_id, recent_count=20)
    print('当前摘要')
    print(summary)

    data = load_summary(session_id)
    print("\n摘要进度：")
    print("已摘要消息数量：",data["summarized_count"])
    print("完整历史消息数量：", len(history.messages))
    print("保留原始消息数量：", len(history.messages) - data["summarized_count"])

if __name__ == "__main__":
    main()