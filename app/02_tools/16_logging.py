import asyncio
import time
import logging
from xml.dom import ValidationErr

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
# ==========================================
# 3. 定义工具参数模型
# ==========================================
class DeviceQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device_id:str = Field(min_length=4, max_length=4, description="设备编号，例如 M001")


DEVICE_DATA = {
    "M001": { "temperature": 85,  "status": "运行正常"},
    "M002": { "temperature": 72,  "status": "运行异常"}
}

# 白名单
ALLOWED_DEVICES = ["M001", "M002"]
# ==========================================
# 4. 定义工具
# ==========================================
@tool(args_schema=DeviceQueryInput)
def get_bearing_temperature(device_id:str) -> int:
    """查询指定设备的轴承温度。"""
    time.sleep(3)
    if device_id not in ALLOWED_DEVICES:
        raise PermissionError(f"无权查询设备:{device_id}")
    if device_id not in DEVICE_DATA:
        raise ValueError(f"设备不存在：{device_id}")
    return DEVICE_DATA[device_id]["temperature"]

@tool(args_schema=DeviceQueryInput)
def get_device_status(device_id:str) -> str:
    """查询指定设备的运行状态。"""
    time.sleep(5)
    if device_id not in ALLOWED_DEVICES:
        raise PermissionError(f"无权查询设备：{device_id}")
    if device_id not in DEVICE_DATA:
        raise ValueError(f"设备不存在：{device_id}")
    return DEVICE_DATA[device_id]["status"]
TOOLS={
    get_bearing_temperature.name:get_bearing_temperature,
    get_device_status.name: get_device_status,
}
# ==========================================
# 6. 执行单个工具
# ==========================================
async def execute_one_tool(tool_call:dict):
    """执行单个工具并记录日志"""
    print("tool_call['name']", tool_call['name'])
    tool_name = tool_call['name']
    tool_id = tool_call['id']
    logger.info("工具开始执行：name=%s, id=%s", tool_name, tool_id)
    if tool_name not in TOOLS:
        error = ValueError(f"不允许调用工具：{tool_name}")
        logger.error("%s", error)
        return tool_call, error
    selected_tool = TOOLS[tool_name]
    try:
        result = await selected_tool.ainvoke(tool_call['args'])
        logger.info("工具执行成功：name=%s, id=%s", tool_name, tool_id)
        return tool_call, result
    except ValidationError as e:
        logger.warning("工具参数校验失败：name=%s, error=%s", tool_name, e)
        return tool_call, e
    except PermissionError as e:
        logger.warning("工具权限不足：name=%s, error=%s", tool_name, e)
        return tool_call, e
    except ValueError as e:
        logger.warning("工具业务执行失败：name=%s, error=%s", tool_name, e)
        return tool_call, e
    except Exception as e:
        logger.warning("工具发生未知异常：name=%s, error=%s", tool_name, e)
        return tool_call, e


# ==========================================
# 7. 并发执行多个工具
# ==========================================
async def execute_tools(tool_calls:list) -> list[ToolMessage]:
    results = await asyncio.gather(*[execute_one_tool(tool_call) for tool_call in tool_calls])

    tool_messages = []
    for tool_call, result in results:
        if isinstance(result, Exception):
            content=f"工具执行失败：{result}"
        else:
            content=str(result)
        tool_messages.append(ToolMessage(content=content, tool_call_id=tool_call['id']))
    return tool_messages
# ==========================================
# 8. 测试入口
# ==========================================
async def main() -> None:
    tool_calls =[
        # {"name":"get_bearing_temperature", "args":{"device_id":"M001"}, "id":"call_001"},
        {"name":"get_device_status", "args":{"device_id":"M003"}, "id":"call_003"},
    ]
    start_time = time.perf_counter()
    tool_messages = await execute_tools(tool_calls)
    elapsed = time.perf_counter() - start_time
    print("\n工具执行结果：")
    for message in tool_messages:
        print(f"ID={message.tool_call_id},结果={message.content} ")
    print(f"\n总耗时：{elapsed:.2f} 秒")


if __name__ == "__main__":
    asyncio.run(main())