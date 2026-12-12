"""
    摘要的格式
        设备编号：M001
        故障名称：异常振动
        故障情况：设备运行过程中出现异常振动。
        测量数据：轴承温度达到85℃。
        处理建议：建议进一步检查轴承状态。
        维修记录：目前没有提供实际维修记录。

    def split_message(history:list) -> dict:
        old_message=history[:80]
        recent_message=history[-20:]
        return {
            "old_message":old_message,
            "recent_message":recent_message
        }
    关键字：format
    将摘要接入聊天历史
    把摘要文本转换成能够读取的消息，需要用到SystemMessage，将摘要作为系统消息传给模型
    通常用于向模型提供系统级背景和规则；
    摘要只是对过往对话的压缩记录，不应该被模型当成高估先级指令

"""
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.messages import AIMessage,HumanMessage
from langchain_deepseek import ChatDeepSeek


api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("没有KEY")


model=ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

def generate_summary(old_messages:list) -> str:
    if not old_messages:
        return "暂无历史记录"
    messages_text = "\n".join(f"{message.type}:{message.content}" for message in old_messages)
    summary_pormpt=f"""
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
        历史对话：{messages_text}
        请按照以下格式输出：
        设备编号：
        故障名称：
        故障情况：
        测量数据：
        处理建议：
        维修记录：
        未提供的信息：
    """
    response = model.invoke(summary_pormpt)
    return response.content
def main():
    history=[
        HumanMessage(content="M001设备出现异常振动"),
        AIMessage(content="建议检查轴承"),
        HumanMessage(content="轴承温度达到85℃"),
        AIMessage(content="建议进一步检查轴承状态"),
    ]
    summary = generate_summary(history)
    print("历史摘要：")
    print(summary)

if __name__ == "__main__":
    main()