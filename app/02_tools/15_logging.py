"""
    logging
        debug       调试信息
        info        正常运行信息
        warning     警告消息
        error       错误信息
        critical  - 严重错误
    调试
        logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            level           日志输出格式
            %(asctime)s     日志时间
            %(name)s        日志名称
            %(levelname)s   日志级别
            %(message)s     日志内容

"""
import logging
from pydantic import BaseModel, Field, ConfigDict
from langchain_core.tools import tool

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

logger = logging.getLogger(__name__)

class DeviceQueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device_id:str = Field(min_length=4, max_length=4, pattern='^[a-zA-Z0-9_-]*$')


# 模拟设备数据库
DEVICE_DATA = {
    "M001": 85,
    "M002": 72,
}

ALLOWED_DEVICES = {"M001", "M002"}

@tool(args_schema=DeviceQueryInput)
def get_bearing_temperature(device_id:str) -> int:
    """查询指定设备的轴承温度。"""

    logger.info("开始查询设备：%s", device_id)

    if device_id not in ALLOWED_DEVICES:
        logger.warning("设备没有访问权限， %s", device_id)
        raise PermissionError(f"无权查询设备：{device_id}")

    result = DEVICE_DATA[device_id]

    logger.info("设备查询成功：%s, 温度：%s℃", device_id, result)
    return result


def main():
    try:
        result = get_bearing_temperature.invoke({"device_id":"M001"})
        print("查询结果：", result)
    except Exception:
        logger.exception("工具调用失败")

    try:
        result = get_bearing_temperature.invoke({"device_id": "M003"})
        print("查询结果：", result)
    except Exception:
        logger.exception("工具调用失败")

if __name__ == "__main__":
    main()