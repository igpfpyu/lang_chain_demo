import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import ToolMessage, HumanMessage

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("Please set DEEPSEEK_API_KEY environment variable")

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

@tool
def get_device_status(device_id:str) -> str:
    """ 查询指定设备的运行状态 """
    device_data = {
        "M001": "状态良好",
        "M002": "状态异常"
    }
    if device_id not in device_data:
        raise ValueError("设备不存在")

    return device_data[device_id]

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
tools = {
    "get_bearing_temperature":get_bearing_temperature,
    "get_device_status":get_device_status
}
model_with_tool = model.bind_tools(list(tools.values()))

def main() -> None:
    question = "请查询 M001 设备的轴承温度"
    messages = [
        HumanMessage(content=question),
    ]
    response = model_with_tool.invoke(messages)
    messages.append(response)
    for tool_call in response.tool_calls:
        tool_name = tool_call['name']
        tool_args = tool_call['args']
        selected_tool = tools[tool_name]
        result = selected_tool.invoke(tool_args)
        print(result.content)
