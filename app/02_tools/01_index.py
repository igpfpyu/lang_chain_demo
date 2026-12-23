"""
    Tool Calling - 工具调用
    模型根据用户的问题，判断是否需要调用外部工具，并生成结构化的调用请求。
    - 模型只负责生成调用请求，并不会自动执行Python函数
    普通模型只能根据已有知识和上下文回答问题。
    如果需要查询实时数据、访问数据库、调用API，就需要借助外部工具。
    完整执行流程
    - 用户提出问题 -> 模型生成工具调用请求 -> Python程序执行工具 -> 将执行结果返回模型 -> 模型生成最终回答
    三个核心概念
    - Tool 定义好的工具、例如 python 函数
    - ToolCall 模型生成的工具调用请求
    - ToolMessage Python执行工具后返回的结果消息

    @tool 装饰器
    将普通 Python 函数转换成 LangChain Tool对象
    @tool(name:str, description:str)
    - name:str                      指定工具名称
    - description:描述              指定工具描述
    - args_schema:Pydantic模型        自定义工具输入参数结构
    - return_direct:bool            是否直接将工具结果返回，不再让模型继续生成
    默认情况下，工具名称来自函数名称，描述可以从 Docstring 获取，函数的名称也需要语义化
    语义化：
        - 名称表达功能：让模型看到名称就能大致理解工具用途
        - 描述明确具体：说明查询什么，不查询什么
        - 参数名称清晰：例如使用device_id，而不是 id 或 value
"""

from langchain_core.tools import tool

@tool
def get_bearing_temperature(device_id:str) -> int: # 声明工具参数 device_id 的类型为字符串，模型后续可以根据用户问题生成这个参数
    """
    查询指定设备的轴承温度。
    Args:device_id: 设备编号。
    """
    device_data={"M001":86,"M002":87}
    if device_id not in device_data:
        raise ValueError(f"设置 {device_id} 不存在")
    return device_data[device_id]

def main():
    print("工具名称：", get_bearing_temperature.name)
    # 查看工具描述
    print("工具描述：", get_bearing_temperature.description)
    # 查看工具参数 Schema
    print("参数结构：", get_bearing_temperature.args)

    # 执行工具
    result = get_bearing_temperature.invoke({"device_id": "M001"}) #invoke 接收字典，是因为工具需要按照参数名称传递输入值
    print("查询结果：", result)

if __name__ == "__main__":
    main()