"""
    上下文窗口管理与 Token 控制
    目标：
    - 理解模型的上下文窗口：模型音效调用能够处理的 Token 问题上限。
        - trim_messages 根据指定策略裁剪消息列表，使其符合 Token 或消息数量限制
            - messages:list - 需要裁剪的消息
            - max_tokens:int - 裁剪后允许保留的 Token 数量上限
            - token_counter:def | class - 计算 Token 数量
                - len 计算消息条数
                - approximate 近似估算 Token
                - model 使用模型的 Token 计算方法
            - strategy:Literal['first', 'last'] - 裁剪策略, 决定保留哪一部分消息，默认"last" (可选参数)
            - allow_partial:bool - 是否允许截断单条消息 默认：False (可选参数)
            - start_on:角色或消息类型 保证裁剪后从指定类型开始 (可选参数)
            - end_on:角色或消息类型 - 保证裁剪后从指定类型结束 (可选参数)
            - include_system:bool - 是否保留原始消息列表开头的 SystemMessage (可选参数)
            - text_splitter - 指定如何拆分消息文本（只有 allow_partial = True 时才会使用
            - 返回裁剪后的消息列表

    - 理解 Token 限制与历史消费管理的关系。
    - 学习如何估算输入 Token
    - 根据 Token 预算动态截取历史消息
    - 将 Token 控制接入 LangChain Runnable

"""

from langchain_core.messages import trim_messages
import inspect

print("方法签名：")
print(inspect.signature(trim_messages))

print("\n方法说明：")
print(inspect.getdoc(trim_messages))