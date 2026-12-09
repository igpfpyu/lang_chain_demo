"""
    RunnableRetry - 失败重试机制
    - Fallback：当前流程失败后，换一个流程执行
    - Retry：当前流程失败后，再尝试执行当前流程
        - with_retry(retry_if_exception_type=(Exception,), wait_exponential_jitter=True, stop_after_attempt=3) 是 Langchain Runnable 提供的方法
        - retry_if_exception_type:tuple[type[baseException], ...]：指定哪些异常类型触发重试，其他异常不会触发重试，而是直接向上抛出。
        - wait_exponential_jitter:bool：是否启用带随机抖动的指数退避等待。
        - stop_after_attempt:int：限制最大尝试次数

"""

from langchain_core.runnables import RunnableLambda

attempt_state = {"count":0}

def analyze_device(data:dict) -> str:
    attempt_state['count'] += 1
    print(f"当前是第 {attempt_state['count']} 次尝试")

    if attempt_state["count"] < 4:
        raise ConnectionError("设备分析服务连接失败")

    return f"设备分析完成：{data['device_info']}"
def fallback_device(data:dict) -> str:
    return f"设备异常：{data['device_info']}"


analyze_chain = RunnableLambda(analyze_device)
fallback_chain = RunnableLambda(fallback_device)
retry_chain = analyze_chain.with_retry(
    retry_if_exception_type=(ConnectionError,),
    wait_exponential_jitter=False,
    stop_after_attempt=3).with_fallbacks(fallbacks=[fallback_chain], exceptions_to_handle=(ConnectionError,))
def main():
    input_data={
        "device_info":"M001 设备运行过程中出现异常振动"
    }
    result = retry_chain.invoke(input_data)
    print("-" * 40)
    print("最终分析结果：")
    print(result)

if __name__ == "__main__":
    main()