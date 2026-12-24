"""
    并发执行多个工具
    - asyncio.gather()
    - 让多个工具同时执行，而不是依次等待
    涉及的方法
    - ainvoke(): Langchain Runnable接口
    - asyncio.gather():并发运行多个异步任务
        - return_exceptions:可选，默认为False， 设置为Ture时将异常作为结果返回。
"""
import asyncio
import time

from langchain_core.tools import tool


@tool
def get_bearing_temperature(device_id:str) -> int:
    """查询指定设备的轴承温度。"""
    device_data={
        "M001":85,
        "M002":72
    }
    if device_id not in device_data:
        raise ValueError(f"设置不存在：${device_id}")
    time.sleep(3)
    return device_data[device_id]

@tool
def get_device_status(device_id:str) -> str:
    """查询指定设备的运行状态。"""
    device_data = {
        "M001": "状态良好",
        "M002": "状态异常"
    }
    if device_id not in device_data:
        raise ValueError(f"设备不存在：{device_id}")
    time.sleep(5)
    return device_data[device_id]
# 异步执行单个工具
async def execute_tool(tool, device_id:str):
    result = await tool.ainvoke({"device_id": device_id})
    return result


tool_calls=[
    {"name": "get_bearing_temperature", "args": {"device_id": "M001"}, "id": "call_001"},
    {"name": "get_device_status", "args": {"device_id": "M001"}, "id": "call_002"},
]

async def main() -> None:
    start_time = time.perf_counter()

    results = await asyncio.gather(
        execute_tool(get_bearing_temperature, "M001"),
        execute_tool(get_device_status, "M001"),
        return_exceptions=True
    )
    for result in results:
        if isinstance(result, Exception):
            print("执行失败：", result)
        else:
            print('执行成功：', result)

    print("轴承温度：", results[0])
    print("设备状态：", results[1])
    elapsed = time.perf_counter() - start_time
    print(f"总耗时：{elapsed:.2f} 秒")

if __name__ == "__main__":
    asyncio.run(main())