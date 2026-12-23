"""
    Tool Calling 循环执行机制
    - 模型可以连续多轮调用工具，直到不再需要调用工具

"""
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise ValueError("DEEPSEEK_API_KEY not set")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

@tool
def get_bearing_temperature(device_id:str) -> int:
    """
    查询指定设备的轴承温度。

    Args:
      device_id: 设备编号。
    """
    device_data={"M001":85, "M002":72}

    if device_id not in device_data:
        raise ValueError(f"设备 {device_id} 不存在")

    return device_data[device_id]

question = ""
messages =[
    HumanMessage(content=question)
]
_tool={
    "get_bearing_temperature":get_bearing_temperature
}
model_with_tool=model.bind_tools(list(_tool.values()), tool_choice="auto")
while True:
    response =model_with_tool.invoke(messages)