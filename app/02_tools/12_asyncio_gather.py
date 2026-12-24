import os
import time
import asyncio
from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, ToolMessage
if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

llm = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})


DEVICE_DATA:dict={
    "M001": {
        "temperature": 85,
        "status": "运行正常",
    },
    "M002": {
        "temperature": 72,
        "status": "运行异常",
    }
}
@tool
def get_bearing_temperature(device_id:str) -> int:
    """查询指定设备的轴承温度，返回温度数值，单位为摄氏度。"""

    time.sleep(3)

    if device_id not in DEVICE_DATA:
        raise ValueError(f"设备不存在：{device_id}")

    return DEVICE_DATA[device_id]["temperature"]

@tool
def get_device_status(device_id:str) -> str:
    """查询指定设备的运行状态，不查询温度。"""

    time.sleep(5)

    if device_id not in DEVICE_DATA:
        raise ValueError(f"设备不存在：{device_id}")

    return DEVICE_DATA[device_id]["status"]
TOOLS = {
    get_bearing_temperature.name: get_bearing_temperature,
    get_device_status.name: get_device_status,
}
# ==================================================
# 6. 将工具绑定到模型
# ==================================================
llm_with_tools = llm.bind_tools(list(TOOLS.values()))


async def execute_one_tool(tool_call:dict):
    """执行单个工具，并保留原始工具调用信息。"""
    tool_name = tool_call['name']
    if tool_name not in TOOLS:
        return tool_call, ValueError(f"不允许调用工具：{tool_name}")
    selected_tool=TOOLS[tool_name]

    try:
        #异步执行工具
        result = await selected_tool.ainvoke(tool_call['args'])
        return tool_call, result
    except Exception as e:
        return tool_call, e

# ==================================================
# 8. 并发执行多个工具
# ==================================================
async def execute_tools(tool_calls:list) -> list[ToolMessage]:
    """并发执行工具，并生成对应的 ToolMessage。"""
    results = await asyncio.gather(*[execute_one_tool(tool_call) for tool_call in tool_calls])
    tool_messages = []
    for tool_call, result in results:
        if isinstance(result, Exception):
            content = f"工具执行失败：{result}"
        else:
            content= str(result)
        tool_message = ToolMessage(content=content, tool_call_id=tool_call['id'])
        tool_messages.append(tool_message)
    return tool_messages

async def main() -> None:
    messages:list[HumanMessage | ToolMessage] = [
        HumanMessage(content="查询 M001 设备的轴承温度和运行状态。")
    ]
    max_rounds = 5
    count =0
    while True:
        print(f"\n 第 {count + 1} 次模型调用")
        response = await llm_with_tools.ainvoke(messages)
        messages.append(response)
        if not response.tool_calls:
            print("\n最终回答：")
            print(response.content)
            break
        if count >= max_rounds:
            raise RuntimeError("超过最大工具调用轮数，停止执行")
        count += 1
        print(f"本轮请求调用工具数量：{len(response.tool_calls)}")

        tool_messages = await execute_tools(response.tool_calls)
        #保存工具执行结果
        messages.extend(tool_messages)

        for message in tool_messages:
            print(f"[工具结果],ID={message.tool_call_id}, 结果={message.content}")

if __name__ == "__main__":
    asyncio.run(main())