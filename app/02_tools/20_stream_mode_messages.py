"""
    stream_mode = "messages"
        updates         获取 Agent 节点状态更新
        values          获取 Agent 当前完整状态
        messages        获取模型生成的消息块及元数据
    & 每次迭代返回一个二元组：
        - token         模型生成的消息块，通常是AIMessageChunk
            - tool_call_chunks 是AIMessageChunk的属性，用来保存尚砋必然完整的工具调用片段；可能包含工具名称、参数等信息
        - metadata      当前消息块对应的运行元数据，通常包含节点名称和消息

    * 如何实时获取模型生成的文本，以及识别模型是否正在请求调用工具。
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
       for token, metadata in agent.stream(agent_input, stream_mode="messages"):
           # if token.content:
           #     print(token.content, end="", flush=True) # end 输出不换行； flush立即刷新转出缓冲区，尽可能实时显示内容
           tool_call_chunks = getattr(token, "tool_call_chunks", [])
           if tool_call_chunks:
               print(f"\n工具调用片段：{tool_call_chunks}")
           # 查看消息来源节点
           # print("\n节点信息：", metadata.get("langgraph_node"))
    except ValueError as e:
        logger.warning("工具参数校验失败：error=%s", e)


if __name__ == "__main__":
    main()