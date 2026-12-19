"""
    bind_tools - 将工具定义绑定到 Chat Model，让模型知道有哪些工具可以调用，以及每个工具需要什么参数
    基本写法：model_with_tools = model.bind_tools([get_bearing_temerature])
    * bind_tools()只是绑定工具定义，不会执行工具函数
    方法参数：
    model.bind_tools(
        tools,                          必填，传入工具列表
        *,
        tool_choice=None,               控制模型如何选择工具
        strict=None,                    是否严格约束工具参数结构
        parallel_tool_calls=None        是否允许并行工具调用
        **kwargs                        Provider 特定的室外参数
    )
    执行机制
    - 定义 python 工具 -> bind_tools() 绑定工具 -> model.invoke() 调用模型 -> 模型决定是否调用工具 -> 返回AIMessage -> 检查AIMessage.tool_calls


"""