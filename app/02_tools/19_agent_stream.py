"""
    invoke():调用一次，等待Agent完成执行后，返回完整结果
    stream():调用一次，逐条返回Agent执行过程中的数据块。可以实时观察执行进度
    * 两者都只需要发起一次调用，stream()不是多次调用Agent，而是一次调用中持续产生输出
    stream(input, config, strem_mode, **kwargs)
        - input:dict                agent输入数据
        - config:RunnableConfig     运行配置
        - stream_mode:str|list      指定返回的数据类型
            values              每次返回 Agent 当前的完整状态，包含此前已经累积的消息
            updates             每次返回某个节点产生的状态更新，只包含本次更新的数据
            messages            返回模型消息及其元数据
        - **kwargs                  其他运行参数

"""

import os
import logging
from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import tool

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
       agent_input = {"messages":[{"role":"user", "content":"查询 M001 的轴承温度和运行状态。"}]}
       for chunk in agent.stream(agent_input, stream_mode="messages"):
           print("\n收到状态更新：")
           print(chunk)
    except ValueError as e:
        logger.warning("工具参数校验失败：error=%s", e)


if __name__ == "__main__":
    main()