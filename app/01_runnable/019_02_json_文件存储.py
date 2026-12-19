"""
    实现增量摘要处理函数

"""
import json
from pathlib import Path
from langchain_deepseek import ChatDeepSeek
SUMMARY_DIR = Path("chat_summary")

model = ChatDeepSeek(model="deepseek-flash",temperature=0.3, extra_body={"thinking":{"type":"disabled"}})


def load_summary(session_id:str) -> dict:
    file_path = SUMMARY_DIR / f"{session_id}.json"
    if not file_path.exists():
        return {
            "summary":"",
            "summarized_count":0
        }
    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)

def update_summary(old_summary:str, new_messages:list):
    if not new_messages:
        return old_summary
    message_text = "\n".join(f"{message.type}:{message.content}" for message in new_messages)
    print(message_text)
    prompt = f"""
        请根据旧摘要和新增对话，生成一份更新后的完整摘要。
        旧摘要：{old_summary}
        新增对话：{message_text}
        要求：
        1. 保留旧摘要中的有效信息。
        2. 合并新增对话中的信息。
        3. 不要丢失设备编号、测量数据及单位。
        4. 区分处理建议和实际维修记录。
        5. 未提供的信息标记为未提供。
        6. 不得自行推测。
    """
    response = model.invoke(prompt)
    return str(response.content)

def save_summary(session_id:str,  summary:str, summarized_count:int):
    """
        保存历史摘要。
       session_id：会话编号
       summary：历史摘要内容
       summarized_count：已经纳入摘要的消息数量
   """
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    file_path = SUMMARY_DIR / f"{session_id}.json"
    data = {"summary":summary, "summarized_count":summarized_count}
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def process_new_messages(history:list, session_id:str, recent_count:int = 20):
    if recent_count <= 0:
        raise ValueError("recent_count 必须大于0")
    # 读取已经保存的摘要
    data = load_summary(session_id)

    old_summary = data['summary']
    summarized_count = data["summarized_count"]

    # 计算可以纳入摘要的消息边界
    eligible_count = max(0, len(history) - recent_count)

    if summarized_count < 0 or (summarized_count > eligible_count):
        raise ValueError("摘要计数与当前历史记录不一致")

    # 找到尚未摘要的旧消息
    new_messages = history[summarized_count:eligible_count]

    #没有新增消息，不需要更新
    if not new_messages:
        return old_summary

    # 将新增消息合并到旧摘要
    new_summary = update_summary(old_summary, new_messages)

    # 保存摘要和实际摘要进度
    save_summary(session_id, new_summary, eligible_count)

    return new_summary
