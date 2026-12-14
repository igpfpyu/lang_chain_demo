"""
    把历史摘要与最近消息组合起来
"""
import os
from asyncio import log

from dotenv import load_dotenv
load_dotenv()

from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, AIMessage

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError("没有KEY")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

def update_summary(old_summary:str, new_messages:list) -> str:
    """
        old_summary:之前保存的摘要
        new_messages 尚未纳入摘要的新信息
        返回：更新后的完整摘要
    """
    print('old_summary', old_summary)
    print('new_messages', new_messages)
    if not new_messages:
        return old_summary

    message_text = "\n".join(f"{message.type}:{message.content}" for message in new_messages)
    print("message_text:", message_text)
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

def main():
    old_summary = "M001设备出现异常振动，轴承温度85℃。"

    new_messages = [
        HumanMessage(content="今天更换了轴承"),
        AIMessage(content="建议继续观察设备运行情况"),
    ]

    context= update_summary(old_summary, new_messages)
    print(context)

if __name__ == "__main__":
    main()