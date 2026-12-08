"""
    bind()
    - Runnable 提供的方法，用于将额外的调用参数绑定到Runnable上，并返回一个新的Runnable
    - 不会立即执行任务，也不会直接返回模型结果
    - 常见使用形式： bound_chain = chain.bind(stop=["结束"]); chain.bind(**kwargs)
    - bind() 没有一组适用于所有Runnable的固定业务参数，它接收的关键字参数会传递给底层Runnable的调用过程
    - 关键理解；bind() 适合处理那些不需要每次都由上游步骤或用户输入提供，但底层Runnable执行时又需要使用的参数
    - bind()不会自动增加函数能力，底层函数必须能够接收绑定的参数，否则可能报错
"""

from langchain_core.runnables import RunnableLambda

def process_text(text:str, stop:list[str] | None=None) -> str:
    # result = text
    # if stop:
    #     for marker in stop:
    #         if marker in result:
    #             result = result.split(marker,1)[0]
    #             break
    # return result
    if not stop:
        return text
    positions = [text.find(marker) for marker in stop if marker in text]
    if positions:
        return text[:min(positions)]
    return text

text_chain =RunnableLambda(process_text)

def main():
    input_text="设备出现异常振动 STOP 后续内容"
    normal_result = text_chain.invoke(input_text, stop=["STOP"])
    print("\n========== 不使用 bind ==========")
    print(normal_result)

    # bound_chain = text_chain.bind(stop=["STOP"])
    # bound_result = bound_chain.invoke(input_text)

    bound_chain = text_chain.bind(stop=["STOP", "END"]) | RunnableLambda(lambda text:f"处理结果：{text}")
    bound_result = bound_chain.invoke(input_text)
    print("\n========== 使用 bind ==========")
    print(bound_result)


if __name__ == "__main__":
    main()