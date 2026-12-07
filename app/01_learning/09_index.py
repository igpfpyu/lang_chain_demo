from langchain_core.runnables import RunnableLambda
def analyze_device(data:dict) -> dict:
    question = data["question"]
    return {
        "question": question,
        "result":f"已收到设备问题：{question}"
    }
analyze_chain = RunnableLambda(analyze_device)
def main():
    single_input = {
        "question":"设备运行时出现异常振动"
    }
    invoke_result = analyze_chain.invoke(single_input)

    print("\n========== invoke ==========")
    print(invoke_result)

    batch_inputs = [
        {"question": "设备运行时出现异常振动"},
        {"question": "电机温度持续升高"},
        {"question": "轴承运行时出现异响"},
    ]
    print("\n========== batch ==========")
    for item in batch_inputs:
        print(item)
    stream_input = {
        "question": "设备运行时出现异常振动",
    }
    print("\n========== stream ==========")
    for chunk in analyze_chain.stream(stream_input):
        print("chunk:", chunk)

if __name__ == "__main__":
    main()