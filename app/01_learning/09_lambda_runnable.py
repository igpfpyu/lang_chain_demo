from langchain_core.runnables import RunnableLambda
def analyze_device(data:dict) -> dict:
    question = data["question"]
    return {
        "question": question,
        "result":f"已收到设备问题：{question}"
    }
def get_risk_level(data:dict) -> str:
    question = data["question"]
    if '异常振动' in question:
        return "高风险"
    elif "温度" in question:
        return "中风险"
    else:
        return "低风险"

analyze_chain = RunnableLambda(analyze_device)
risk_level= RunnableLambda(get_risk_level)
def main():
    single_input = {
        "question":"设备运行时出现异常振动"
    }
    invoke_result = analyze_chain.invoke(single_input)
    risk_result = risk_level.invoke(single_input)
    combined_chain = (analyze_chain | RunnableLambda(lambda data:{**data, "risk_level":get_risk_level(data)}))
    combined_result = combined_chain.invoke(single_input)
    print("\n========== invoke ==========")
    print(invoke_result)
    print("\n========== rick ==========")
    print(risk_result)

    print('combined_chain', combined_result)

    batch_inputs = [
        {"question": "设备运行时出现异常振动"},
        {"question": "电机温度持续升高"},
        {"question": "轴承运行时出现异响"},
    ]
    batch_result = analyze_chain.batch(batch_inputs)
    print("\n========== batch ==========")
    for item in batch_result:
        print(item)

    batch_risk_results = risk_level.batch(batch_inputs)
    print("\n========== bach_risk_level ==========")
    for item in batch_risk_results:
        print(item)

    stream_input = {
        "question": "设备运行时出现异常振动",
    }
    print("\n========== stream ==========")
    for chunk in analyze_chain.stream(stream_input):
        print("chunk:", chunk)

    print("\n========== stream_risk_level ==========")
    for chunk in  risk_level.stream(stream_input):
        print("chunk:", chunk)
if __name__ == "__main__":
    main()