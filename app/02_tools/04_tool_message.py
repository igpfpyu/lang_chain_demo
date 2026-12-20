"""
    ToolMessage
    - 需要把结果包装成 ToolMessage，再交还模型，让模型根据真实查询结果组织回答

"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import ToolMessage

@tool
def get_bearing_temperature(device_id:str) -> int:
    """
    查询指定设备的轴承温度。

    Args:
       device_id: 设备编号。
    """
    print('device_id;', device_id)
    deivce_data = {
        "M001":85,
        "M002":72
    }
    if device_id not in deivce_data:
        raise ValueError(f"设备 {device_id} 不存在")

    return deivce_data[device_id]

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
# _tools = {
#     'get_bearing_temperature':get_bearing_temperature
# }
model_with_tools = model.bind_tools([get_bearing_temperature])

def main()->None:
    tool_message = ToolMessage(content="85", tool_call_id="call_001") # tool_call_id:对应模型发出的工具调用ID。 name:str(可选）工具名称。 status:str(可选)，执行状态
    _tools = {
        'get_bearing_temperature':get_bearing_temperature
    }
    response = model_with_tools.invoke("请查询 M001 设备的轴承温度")
    tool_call = response.tool_calls[0]
    tool_name = tool_call["name"]
    tool_args = tool_call["args"]
    selected_tool = _tools [tool_name]
    result = selected_tool.invoke(tool_args)
    print(result)
    # 5. 查看模型返回结果
    print("模型普通回答：", response.content)

    # 6. 查看工具调用请求
    print("工具调用请求：", response.tool_calls)

if __name__ == "__main__":
    main()