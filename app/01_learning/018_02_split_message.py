"""
    把历史摘要与最近消息组合起来
"""
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, AIMessage

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError("没有KEY")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
def generate_summary(old_messages:list) -> str:
    if not old_messages:
        return "暂无历史记录"
    messages_text = "\n".join(f"{message.type}:{message.content}" for message in old_messages)
    summary_prompt = f"""
    你是工业设备历史记录整理助手。

    请根据以下历史对话生成摘要。

    必须遵守以下规则：
    1. 保留设备编号。
    2. 保留故障名称和故障现象。
    3. 保留测量数据和单位。
    4. 保留维修建议和实际维修记录，并明确区分。
    5. 历史中没有提供的信息，标记为“未提供”。
    6. 不允许推测或编造任何设备数据。
    7. 尽量简洁，但不能遗漏重要事实。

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
    respnse = model.invoke(summary_prompt)
    return respnse.content

def prepare_history_context(history:list,recent_count:int=20) -> list:
    """
        将较早的历史消息压缩成摘要，并保留最近的原始消息。
        history：完整历史消息列表
        recent_count：需要保留的最近消息数量，默认20条
        返回：摘要消息 + 最近的原始消息
    """
    if recent_count <= 0:
        raise ValueError("recent count 必须大于0")

    if len(history) <= recent_count:
        return history
    old_messages=history[:-recent_count]
    recent_messages=history[-recent_count:]
    summary = generate_summary(old_messages)

    summary_message = HumanMessage(content=f"以下是此前对话的历史摘要，仅供参考：\n{summary}")
    return [summary_message] + recent_messages

def update_summary(old_summary:str, new_message:list) -> str:
    """
        old_summary:之前保存的摘要
        new_messages 尚未纳入摘要的新信息
        返回：更新后的完整摘要
    """
    message_text = "\n".join(f"{message.type}:{message.content}" for message in new_message)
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
    return response.content

def main():
    old_summary = "M001设备出现异常振动，轴承温度85℃。"

    new_messages = [
        HumanMessage(content="今天更换了轴承"),
        AIMessage(content="建议继续观察设备运行情况"),
    ]
    # new_messages.append(HumanMessage(content=old_summary))
    # history = [
    #     HumanMessage(content="M001设备出现异常振动"),
    #     AIMessage(content="建议检查轴承"),
    #     HumanMessage(content="轴承温度达到85℃"),
    #     AIMessage(content="建议进一步检查轴承状态"),
    # ]
    context= update_summary(old_summary, new_messages)
    print(context)
    # for message in context:
    #     print(f"{message.type}:{message.content}")

if __name__ == "__main__":
    main()