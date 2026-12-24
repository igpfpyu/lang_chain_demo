"""
    Tool Calling 循环执行机制
    - 模型可以连续多轮调用工具，直到不再需要调用工具

"""
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")


@tool
def get_bearing_temperature(device_id: str) -> int:
    """
    查询指定设备的轴承温度。

    Args:
        device_id: 设备编号。
    """
    device_data = {
        "M001": 85,
        "M002": 72
    }

    if device_id not in device_data:
        raise ValueError(f"设备不存在：{device_id}")

    return device_data[device_id]


@tool
def get_device_status(device_id: str) -> str:
    """
    查询指定设备当前的运行状态，不查询温度。

    Args:
        device_id: 设备编号。
    """
    device_data = {
        "M001": "状态良好",
        "M002": "状态异常"
    }

    if device_id not in device_data:
        raise ValueError(f"设备不存在：{device_id}")

    return device_data[device_id]

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

tools = {
    "get_bearing_temperature":get_bearing_temperature,
    "get_device_status":get_device_status
}

model_with_tool = model.bind_tools(list(tools.values()), parallel_tool_calls=True)

# 工具白名单
allowed_tools = {
    "get_bearing_temperature",
    "get_device_status"
}

def run_tool_calling(question:str) -> str:
    """
        执行模型工具调用循环。
        Args:
            question: 用户提出的问题。
        Returns:
            模型最终回答。
    """
    messages = [
        HumanMessage(content=question)
    ]
    max_rounds = 5
    count = 0
    while True:
        response = model_with_tool.invoke(messages)
        messages.append(response)
        print(f"\n 第 {count + 1} 次模型调用")
        if not response.tool_calls:
            print('模型没有请求调用工具，生成最终回答')
            return response.content
        if count >= max_rounds:
            raise RuntimeError(f"超过最大工具调用轮数：{max_rounds}")
        count += 1
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            print(f"\n工具名称：{tool_name}")
            print(f"工具参数：{tool_args}")
            try:
                if tool_name not in allowed_tools:
                    raise ValueError(f"不允许调用工具：{tool_name}")

                if tool_name not in tools:
                    raise ValueError(f"工具不存在：{tool_name}")

                selected_tool = tools[tool_name]
                result = selected_tool.invoke(tool_args)
                content = str(result)
                print(f"工具结果：{content}")
            except Exception as e:
                content = f"工具执行失败：{e}"
                print(content)
            tool_message = ToolMessage(content=content, tool_call_id=tool_call_id)
            messages.append(tool_message)

def main() -> None:
    question = (
        "请查询 M999 设备的轴承温度和当前运行状态，"
        "并根据查询结果进行简要分析。"
    )
    print(f"用户问题：{question}")
    try:
        final_answer = run_tool_calling(question)
        print("\n最终回答：")
        print(final_answer)
    except Exception as e:
        print(f"\n程序执行失败：{e}")


if __name__ == "__main__":
    main()