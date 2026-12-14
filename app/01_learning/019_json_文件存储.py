"""
    JSON_文件存储
    把历史摘要保存到本地JSON，程序重启后可以直接读取，不必重复用DeepSeek生成摘要

    JSON 是python标准库
    json.dump(obj, fp, ensure_ascii=False, indent=2) - 将 Python 数据写入 JSON 文件
        - obj:Python 对象
        - fp:文件对象，写入目标
        - ensure_ascii:bool 是否将非ASCII字符转义
        - indent:int | str - JSON 缩进格式
    json.load(fp) - 从 JSON 文件读取数据，并转换为 Python 对象
        - fp 文件对象 必填 要读取的JSON文件
        - 返回值：根据 JSON 内容转换为Python 字典、列表、字符串等对象
"""

import json
from pathlib import Path

SUMMARY_DIR=Path("chat_summary")

def save_summary(session_id:str, summary:str, summarized_count:int) -> None:
    """
        保存历史摘要。

        session_id：会话编号
        summary：历史摘要内容
        summarized_count：已经纳入摘要的消息数量
    """
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    file_path = SUMMARY_DIR / f"{session_id}.json"
    data = {
        "summary":summary,
        "summarized_count":summarized_count
    }
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

def load_summary(session_id:str) -> dict:
    """ 读取指定会话的历史摘要 """
    file_path = SUMMARY_DIR / f"{session_id}.json"

    if not file_path.exists():
        return {
            "summary":"",
            "summarized_count":0
        }
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)

def main() -> None:
    session_id="M001"
    save_summary(session_id=session_id, summary="M001设备出现异常振动，轴承温度85℃。", summarized_count=80)

    # 读取摘要
    data = load_summary(session_id)
    print("历史摘要：",data["summary"])
    print("已摘要消息数量：", data["summarized_count"])

if __name__ == "__main__":
    main()