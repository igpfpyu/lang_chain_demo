"""
    withFallbacks
    异常兜底机制
    当langchain 的主处理流程执行失败时，自动切换到备用处理流程
    RunnableWithFallbacks 是 lanchain core 中用于处理备用执行流程的 Runnable 类型。
    实际开发中，我们通常不直接创建这个类，而是调用Runnable提供的：
    - chain.with_fallbacks(...)
    - 返回一个包装后的 Runnable。执行时先尝试主流程，遇到符合条件的异常后，再依次尝试备用流程
    可能遇到的以异常问题：
    - 主模型服务暂时不可用。
    - 请求超时
    - 主处理函数执行时发生异常
"""
