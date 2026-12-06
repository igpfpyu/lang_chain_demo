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
        "handler": "普通信息处理链",
        "message": "当前信息未发现明显的温度或轴承异常关键词，可以继续补充设备信息。",
        "priority": "low",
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

def is_high_risk(data:dict) ->bool:
    """判断是否为高风险"""
    return data['risk_level'] == "high"

def is_medium_risk(data:dict) -> bool:
    """判断是否为中风险"""
    return data['risk_level'] == "medium"

def main():
    input_data={
        "question":"工业设备轴承温度异常升高"
    }
    preprocess_chain = RunnableLambda(lambda data:{
        **data,
        "risk_level":get_risk_level(data)
    })
    branch_chain = RunnableBranch(
        (RunnableLambda(is_high_risk), RunnableLambda(emergency_handler)),
        (RunnableLambda(is_medium_risk), RunnableLambda(normal_handler)),
        RunnableLambda(general_handler),
    )
    chain = preprocess_chain | branch_chain
    result = chain.invoke(input_data)

    # 6. 输出
    print("\n========== 原始输入 ==========")
    print(input_data)

    print("\n========== 风险判断 ==========")
    print("风险等级：", get_risk_level(input_data))

    print("\n========== 分支处理结果 ==========")
    print(result)

if __name__ == "__main__":
    main()