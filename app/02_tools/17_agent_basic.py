
import os
import logging
from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import tool
from langchain_core.messages import AIMessage,ToolMessage

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("not DEEP")


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
# ==========================================
# 1. 定义设备数据
# ==========================================
DEVICE_DATA = {
    "M001": {
        "temperature": 85,
        "status": "运行正常"
    },
    "M002": {
        "temperature": 72,
        "status": "运行异常"
    }
}


# ==========================================
# 2. 定义工具
# ==========================================
@tool
def get_bearing_temperature(device_id: str) -> int:
    """查询指定设备的轴承温度。"""
    if device_id not in DEVICE_DATA:
        raise ValueError(f"设备不存在：{device_id}")

    return DEVICE_DATA[device_id]["temperature"]


@tool
def get_device_status(device_id: str) -> str:
    """查询指定设备的运行状态。"""
    if device_id not in DEVICE_DATA:
        raise ValueError(f"设备不存在：{device_id}")

    return DEVICE_DATA[device_id]["status"]

tools = [
    get_bearing_temperature,
    get_device_status
]

# ==========================================
# 3. 初始化模型
# ==========================================
model = ChatDeepSeek(
    model="deepseek-flash",
    temperature=0.3,
    extra_body={"thinking": {"type": "disabled"}}
)
# ==========================================
# 4. 创建 Agent
# ==========================================
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="你是一个工业设备助手，可以使用工具查询设备温度和运行状态。"
)

def main():
    try:
        result = agent.invoke({"messages":[{"role":"user", "content":"查询 M999 的轴承温度和运行状态。"}]})
        # final_message = result['messages'][-1]

        # print("Agent 最终回答：")
        # print(final_message.content)
        # 替换
        for index, message in enumerate(result['messages']):
            print(f"\n========== 第 {index + 1} 条消息 ==========")
            print(f"消息类型：{type(message).__name__}")
            print(f"消息内容：{message.content}")

            if isinstance(message, AIMessage):
                print(f"工具调用：{message.tool_calls}")

            if isinstance(message,ToolMessage):
                print(f"工具调用 ID：{message.tool_call_id}")
    except ValueError as e:
        logger.warning("工具参数校验失败：error=%s", e)


if __name__ == "__main__":
    main()