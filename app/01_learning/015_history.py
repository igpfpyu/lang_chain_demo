"""
    RunnableWithMessageHistory - 对话历史管理
    是 LangChain Core 提供的一个 Runnable 包装类
    - 保存用户与模型之间的消息
    - 在后续调用时读取之前的消息
    - 根据会话ID区分不同用户或不同会话
    - 将历史消息传递给模型，让模型获得上下文

    通常用于聊天机器人、多轮问答、设备故障连续分析等场景
    常见初始化形式：
    RunnableWithMessageHistory(
        runnable,                       被包装的执行链
        get_session_history,            根据会话 ID 获取历史记录
        input_messages_key=None,        指定当前用户消息所在的字典键
        output_messages_key=None,       指定模型回复所在的字典键
        history_messages_key=None       指定历史消息注入的字典键
        history_factory_config=None     自定义历史记录工厂的配置参数
    )
"""
from langchain_core.runnables.history import RunnableWithMessageHistory
# 不是 RunnableLambda的替代品，而是包装已有的Runnable，让它具备消息历史管理能力
