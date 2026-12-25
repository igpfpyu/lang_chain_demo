"""
    args_schema
    装饰器的套数
    作用：指定工具的输入参数Schema，由Pydantic模型定义参数结构和校验规则

"""

import os
import asyncio
from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from pydantic import BaseModel, Field


if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("Please set DEEPSEEK_API_KEY env variable")

class DeviceQueryInput(BaseModel):
    device_id:str = Field(min_length=4, max_length=4, pattern=r"^M\d{3}$", description="设备编号，例如：M001")
# 2. 模拟设备数据库
DEVICE_DATA = {
    "M001": 85,
    "M002": 72,
    "M003":90
}

ALLOWED_DEVICES = {"M001", "M002"}

@tool(args_schema=DeviceQueryInput)
def get_bearing_temperature(device_id:str) -> int:
    """查询指定设备的轴承温度"""
    if device_id not in ALLOWED_DEVICES:
        raise PermissionError(f"无权查询设备：{device_id}")

    if device_id not in DEVICE_DATA:
        raise SystemExit("Please set DEEPSEEK_API_KEY env variable")

    return DEVICE_DATA[device_id]

result = get_bearing_temperature.invoke({"device_id":"M001"})

print(f"查询结果：{result}")

try:
    result = get_bearing_temperature.invoke({"device_id":"ABC"})
    print(f"查询结果：{result}")
except Exception as e:
    print(f"参数校验失败：{e}")