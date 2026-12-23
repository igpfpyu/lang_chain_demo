"""
    tool_choice
    - 控制模型是否必须调用工具，以及工具选择范围
    - model.bind_tools(tools, tool_choice="auto")
        - auto 模型自行决定是滞调用工具
        - none 不调用工具
        - any 必须调用至少一个工具
        - required 必须调用至少一个工具（部分模型 / provider 使用）
"""
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, ToolMessage

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

@tool(return_direct=True)
def get_device_status(device_id:str) -> str:
    """ 查询指定设备的运行状态 """
    device_data={
        "M001": "状态良好",
        "M002": "状态异常"
    }
    if device_id not in device_data:
        raise ValueError("设备不存在")

    return device_data[device_id]

@tool
def get_bearing_temperature(device_id:str) -> str:
    """
    查询指定设备的轴承温度。

    Args:
      device_id: 设备编号。
    """
    device_data={"M001":85, "M002":72}

    if device_id not in device_data:
        raise ValueError(f"设备 {device_id} 不存在")

    return device_data[device_id]

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

_tools = {
    "get_device_status":get_device_status,
    "get_bearing_temperature":get_bearing_temperature
}

model_with_tool = model.bind_tools(list(_tools.values()), tool_choice="none")

def main() -> None:
    question="你好，请介绍一下你自己"
    messages=[
        HumanMessage(content=question)
    ]
    response = model_with_tool.invoke(messages)
    messages.append(response)
    for tool_call in response.tool_calls:
        tool_name = tool_call['name']
        tool_args = tool_call['args']
        selected_tool = _tools[tool_name]
        print('selected_tool:', selected_tool.return_direct)
        result = selected_tool.invoke(tool_args)
        if selected_tool.return_direct:
            print(result)
            return
        tool_messages = ToolMessage(content=str(result), tool_call_id=tool_call['id'])
        messages.append(tool_messages)

    final_response = model_with_tool.invoke(messages)
    print("\n最终回答")
    print(final_response.content)

if __name__ == "__main__":
    main()