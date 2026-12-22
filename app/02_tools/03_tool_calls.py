"""
    AIMessage.tool_calls
    - 当模型判断需要调用工具时，返回的 AIMessage 中可能包含 tool_calls
    代码：
        response = model_with_tools.invoke("") # response 是模型返回的AIMessages
        print(response.tool_calls) 模型生成的工具调用请求列表， 列表可能包含一个或多个工具调用
    如何判断模型是否调用工具
        if response.tool_calls:
            print("模型请求调用工具")
        else:
            print("模型直接回答");

"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

@tool
def get_bearing_temperature(device_id:str) -> int:
    """
    查询指定设备的轴承温度。

    Args:
       device_id: 设备编号。
    """
    print('device_id;', device_id)
    device_data = {
        "M001":85,
        "M002":72
    }
    if device_id not in device_data:
        raise ValueError(f"设备 {device_id} 不存在")

    return device_data[device_id]

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
# _tools = {
#     'get_bearing_temperature':get_bearing_temperature
# }
model_with_tools = model.bind_tools([get_bearing_temperature])

def main()->None:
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