"""
    withFallbacks
    异常兜底机制
    当langchain 的主处理流程执行失败时，自动切换到备用处理流程
    RunnableWithFallbacks 是 lanchain core 中用于处理备用执行流程的 Runnable 类型。
    实际开发中，我们通常不直接创建这个类，而是调用Runnable提供的：
    - chain.with_fallbacks(fallbacks, exceptions_to_handle=(ValueError, ConnectionError), exception_key=None)
        - fallbacks:Sequence[Runnable] 指定备用流程，可以传入一个或多个Runnable，按列表顺序依次尝试，直到某个流程成功或全部失败。
        - exceptions:tuple[type[BaseException], ...] 指定我哪些异常可以触发备用流程
        - exception_key:str | None 指定一个字典键名，将主流程发生的异常对象传递给备用流程。使用这个参数时，主流程和备用流程都必须接受字典输入
    - 返回一个包装后的 Runnable:RunnableWithFallbacks。执行时先尝试主流程，遇到符合条件的异常后，再依次尝试备用流程
    - 不会在调用with_fallbakcs()时立即执行任务，而是在之后调用invoke()、batch()等方法时才执行。
    可能遇到的以异常问题：
    - 主模型服务暂时不可用。
    - 请求超时
    - 主处理函数执行时发生异常
    兜底机制处理的是异常，不是自动判断模型回答质量，如果主流程正常返回了错误文本，例如：“分析失败”，它不会因为这段文字就自动切换备用流程。
"""
from langchain_core.runnables import RunnableLambda

def primary_analysis(data:dict) -> ConnectionError | str:
    if data['simulate_failure']:
        raise ConnectionError("主分析服务暂时不可用")
    return f"主分析完成:{data['device_info']}"

def fallback_analysis(data:dict) -> str:
    print("执行第一个备用流程")
    raise ConnectionError("第一个备用流程也不可用")

def second_fallback(data:dict) -> str:
    print("执行第二个备用流程")
    return (
        f"备用分析流饭已启动：{data['device_info']}"
        "请人工检查设备状态，必要时按照现场安全规程处理。"
    )
primary_chain = RunnableLambda(primary_analysis)

fallback_chain = RunnableLambda(fallback_analysis)

second_chain = RunnableLambda(second_fallback)

safe_chain = primary_chain.with_fallbacks(fallbacks=[fallback_chain, second_chain], exceptions_to_handle=(ConnectionError,))

def main():
    normal_input = {
        "device_info":"M001 设备出现异常振动",
        "simulate_failure":False
    }

    normal_result = safe_chain.invoke(normal_input)

    print("测试一：")
    print(normal_result)

    print("-" * 40)
    failure_input = {
        "device_info": "M002 设备出现异常振动",
        "simulate_failure": True,
    }
    failure_result = safe_chain.invoke(failure_input)
    print("测试二：")
    print(failure_result)


if __name__ == "__main__":
    main()