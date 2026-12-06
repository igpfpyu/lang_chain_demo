"""
    branch
    根据输入条件，自动选择对应的处理链
    例如：用户提交劥故障问题后，可以根据风险等级决定后续处理流程
"""
from langchain_core.runnables import RunnableBranch, RunnableLambda


def get_risk_level(data:dict) -> str:
    question= data["question"]
    if "轴承" in question and "温度" in question:
        return "high"
    if "温度" in  question:
        return "medium"
    return "low"
def emergency_handler(data:dict) -> dict:
    """ 低风险：普通信息处理 """
    return {
        "risk_level":data["risk_level"],
        "handle":"普通信息处理链",
        "message":"当前信息未发现明显的温度或轴承异常关键词，可以继续补充设备信息",
        "priority":"low"
    }

def is_high_risk(data:dict) ->bool:
    return data['risk_level'] == "high"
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
        ()
    )


if __name__ == "__main__":
    main()