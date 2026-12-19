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