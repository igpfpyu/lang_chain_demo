"""
    ToolMessage
    - 需要把结果包装成 ToolMessage，再交还模型，让模型根据真实查询结果组织回答
        - content:str或内容块       工具执行结果
        - tool_call_id:str         对应模型发出的工具调用ID
        - name:str(可选）          工具名称
        - status:str(可选）        执行状态，通常为 success 或 error
    - 最重要的是 tool_call_id
        - 用于关联模型之前发出的工具调用请求，告诉模型这条结果属于哪一次工具调用，用于让模型将工具结果与之前的调用请求关联起来


"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import ToolMessage, HumanMessage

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
    deivce_data = {"M001":85,  "M002":72}
    if device_id not in deivce_data:
        raise ValueError(f"设备 {device_id} 不存在")

    return deivce_data[device_id]

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
# 为什么需要这个字典？ 因为模型返回的 tool_calls 只有工具名称，我们需要通过名称找到真正的 Python 工具对象。
_tools = {
    'get_bearing_temperature':get_bearing_temperature
}
# 将获取到的字典视图转换成列表。这样模型就知道有哪些工具可以使用。
model_with_tools = model.bind_tools(list(_tools.values()))

def main()->None:
    #这里创建了一个消息列表。
    question = "请查询 M001 设备的轴承温度"
    messages= [
        HumanMessage(content=question) #用户的角色
    ]
    # 将用户消息发送给模型。
    # 模型判断需要查询设备温度，于是返回：
    response = model_with_tools.invoke(messages)
    #这行非常重要。它把模型返回的 AIMessage 保存到消息列表。
    messages.append(response)

    for tool_call in response.tool_calls:
        tool_name = tool_call['name']
        tool_args = tool_call['args']
        selected_tool = _tools[tool_name]

        result = selected_tool.invoke(tool_args)

        print(f"工具名称：{tool_name}")
        print(f"工具参数：{tool_args}")
        print(f"工具结果：{result}")

        tool_message = ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        messages.append(tool_message)

    final_response = model_with_tools.invoke(messages)
    print("\n最终回答：")
    print(final_response.content)


if __name__ == "__main__":
    main()