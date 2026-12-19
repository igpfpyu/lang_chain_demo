"""
    branch
    根据输入条件，自动选择对应的处理链
    例如：用户提交故障问题后，可以根据风险等级决定后续处理流程
"""
from langchain_core.runnables import RunnableBranch, RunnableLambda


def get_risk_level(data:dict) -> str:
    question= data["question"]
    if "轴承" in question and "温度" in question:
        return "high"
    if "温度" in  question:
        return "medium"
    return "low"
def general_handler(data:dict) -> dict:
    """低风险：普通信息处理"""
    return {
        "risk_level": data["risk_level"],
        "handler": "默认兜底处理链",
        "message": "无法匹配现有处理规则，请补充设备信息或检查分支配置。",
        "priority": "unknown",
    }
def normal_handler(data:dict) -> dict:
    """中风险：常规故障处理"""
    return {
        "risk_level": data["risk_level"],
        "handler": "常规故障处理链",
        "message": "建议检查设备温度变化趋势和散热情况。",
        "priority": "medium",
    }
def emergency_handler(data:dict) -> dict:
    """高风险：紧急故障处理"""
    return {
        "risk_level": data["risk_level"],
        "handler": "紧急故障处理链",
        "message": "检测到轴承温度异常，建议立即安排现场检查。",
        "priority": "high",
    }
def low_handler(data:dict) -> dict:
    return {
        "risk_level": data["risk_level"],
        "handler": "工业设备运行声音正常",
        "message": "工业设备运行声音正常",
        "priority": "low",
    }
def is_high_risk(data:dict) ->bool:
    """判断是否为高风险"""
    return data['risk_level'] == "high"

def is_medium_risk(data:dict) -> bool:
    """判断是否为中风险"""
    return data['risk_level'] == "medium"

def is_low_risk(data:dict) -> bool:
    return data['risk_level'] == "low"

def main():
    # input_data=[
    #     {"question": "工业设备轴承温度异常升高"},
    #     {"question": "工业设备温度异常升高"},
    #     {"question": "工业设备运行声音正常"},
    # ]

    test_cases = [
        {"question": "工业设备轴承温度异常升高"},
        {"question": "工业设备温度异常升高"},
        {"question": "工业设备运行声音正常"},
    ]

    # 预处理链：增加风险等级
    preprocess_chain = RunnableLambda(lambda data:{**data, "risk_level":get_risk_level(data)})

    branch_chain = RunnableBranch(
        (RunnableLambda(is_high_risk), RunnableLambda(emergency_handler)),
        (RunnableLambda(is_medium_risk), RunnableLambda(normal_handler)),
        (RunnableLambda(is_low_risk), RunnableLambda(low_handler)),
        RunnableLambda(general_handler)
    )
    chain = preprocess_chain | branch_chain
    for t in test_cases:
        result = chain.invoke(t)
        # 6. 输出
        print("\n========== 测试结果 ==========")
        print("问题：", t["question"])
        print("风险等级：", result["risk_level"])
        print("执行链：", result["handler"])
        print("处理建议：", result["message"])

if __name__ == "__main__":
    main()