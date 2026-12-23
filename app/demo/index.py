import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, ToolMessage

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

@tool
def get_bearing_temperature(device_id:str) -> int:
    """
        查询指定设备的轴承温度。
        Args:
            device_id: 设备编号。
    """
    device_data={"M001":85, "M002":72}
    if device_id not in device_data:
        raise ValueError("not Value")
    return device_data[device_id]
def get_type_temperature(device_id:str) -> str:
    """
        查询指定设备的运行状态
        Args：
            device_id:设备编号
    """
    device_data = {"M001": "状态良好", "M002": "状态异常"}
    if device_id not in device_data:
        raise ValueError("not Value")
    return device_data[device_id]


model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

_tool = {
    "get_bearing_temperature":get_bearing_temperature
}

model_with_tool=model.bind_tools(list(_tool.values()))

def main()->None:
    question = "请查询 M001 设备的轴承温度"
    messages = [
        HumanMessage(content=question),
    ]
    response = model_with_tool.invoke(messages)
    messages.append(response)

    for tool_call in response.tool_calls:
        tool_name=tool_call['name']
        tool_args=tool_call['args']
        selected_tool=_tool[tool_name]
        result = selected_tool.invoke(tool_args)
        print(f"工具名称：{tool_name}")
        print(f"工具参数：{tool_args}")
        print(f"工具结果：{result}")
        tool_message = ToolMessage(content=str(result), tool_call_id=tool_call['id'])
        messages.append(tool_message)

    final_response = model_with_tool.invoke(messages)
    print("\n最终回答：")
    print(final_response.content)


if __name__ == "__main__":
    main()