import asyncio
import time

from langchain_core.tools import tool
from langchain_core.messages import ToolMessage


# 模拟设备数据库
DEVICE_DATA = {
    "M001":{
        "temperature": 85,
        "status": "运行正常",
    },
    "M002":{
        "temperature": 72,
        "status": "运行异常",
    }
}

@tool
def get_bearing_temperature(device_id:str) -> str:
    """查询指定设备的轴承温度。"""
    time.sleep(3)
    if device_id not in DEVICE_DATA[device_id]:
        raise ValueError(f"设置不存在：{device_id}")
    return DEVICE_DATA[device_id]["temperature"]

@tool
def get_device_status(device_id:str) -> str:
    """查询指定设备的运行状态。"""
    time.sleep(5)
    if device_id not in DEVICE_DATA:
        raise ValueError(f"设备不存在：{device_id}")
    return DEVICE_DATA[device_id]['status']

TOOLS={
    get_bearing_temperature.name:get_bearing_temperature,
    get_device_status.name:get_device_status
}
async def execute_one_tool(tool_call:dict):
    """执行单个工具，并保留原始工具调用信息。"""
    tool_name = tool_call['name']
    if tool_name not in TOOLS:
        return tool_call, ValueError(F"不允许调用工具：{tool_name}")
    selected_tool = TOOLS[tool_name]
    try:
        result = await selected_tool.ainvoke(tool_call['args'])
        return tool_call, result
    except Exception as e:
        return tool_call, e



async def execute_tools(tool_calls:list) -> list[ToolMessage]:
    """ 并发执行多个工具，并生成对应的 ToolMessage。 """
    results = await asyncio.gather(*[execute_one_tool(tool_call) for tool_call in tool_calls])
    tool_messages = []
    for tool_call, result in results:
        if isinstance(result, Exception):
            content=f"工具执行失败：{result}"
        else:
            content = str(result)
        tool_messages.append(ToolMessage(content=content, tool_call_id=tool_call["id"]))
    return tool_messages

async def main() -> None:
    tool_calls = [
        {"name":"get_bearing_temperature", "args":{"device_id": "M001"},"id":"call_001"},
        {"name":"get_device_status", "args":{"device_id": "M999"},"id":"call_002"}
    ]
    start_time = time.perf_counter()
    tool_message = await execute_tools(tool_calls)
    elapsed = time.perf_counter() - start_time

    for message in tool_message:
        print(
            f"调用ID：{message.tool_call_id}，"
            f"执行结果：{message.content}"
        )
    print(f"总耗时：{elapsed:.2f} 秒")

if __name__ == "__main__":
    asyncio.run(main())