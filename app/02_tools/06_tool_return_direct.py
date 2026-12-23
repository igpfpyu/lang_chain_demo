"""
    return_direct
    - 作用：控制工具执行后，是否直接将工具结果返回给调用方，而不再交给模型生成最终回答。
        - False：工具执行后，将结果交给模型，模型继续生成回答。
        - True：工具执行后，工具结果直接作为最终输出，不再让模型继续生成回答。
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

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

_tools = {
    "get_device_status":get_device_status
}

model_with_tool = model.bind_tools(list(_tools.values()))

def main() -> None:
    question="请查询 M001 设备的轴承温度"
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