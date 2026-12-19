"""
    runnablethrough.assign()
        保留原始输入，给数据补充信息
    runnableParallel
        同时安排多个分析任务
"""
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda


def normalize_question(data:dict) -> str:
    """去除问题首尾空格"""
    return data['question'].strip()

def get_question_length(data:dict) -> int:
    """计算问题长度"""
    return len(data['question'].strip())

def contains_temperature(data:dict) -> bool:
    """判断问题是否包含温度关键词"""
    return "温度" in data["question"]

def contains_bearing(data:dict) -> bool:
    """判断问题是否包含轴承关键词"""
    return "轴承" in data["question"]



def analyze_cause(data:dict) -> str:
    """模拟故障原因分析"""
    if data["contains_bearing"] and data["contains_temperature"]:
        return "可能与轴承润滑不足、磨损或散热异常有关，需要进一步检查。"

    if data["contains_temperature"]:
        return "可能与设备负载、散热或温度传感器异常有关。"

    return "当前信息不足，需要补充设备运行数据。"

def analyze_risk(data:dict) -> str:
    """模拟风险等级判断"""
    if data["contains_temperature"] and data["contains_bearing"]:
        return "中高风险：建议尽快检查轴承温度及运行状态。"
    if data["contains_temperature"]:
        return "中等风险：建议检查温度变化趋势。"
    return "暂无法判断：需要更多设备运行信息。"

def generate_maintenance_advice(data:dict) -> str:
     """模拟维修建议"""
     if data["contains_bearing"]:
         return "检查轴承润滑、磨损情况及安装状态。"
     return "建议采集设备运行参数后进一步分析。"

def generate_stop_advice(data:dict) -> str:
    """模拟停机建议"""
    if data["contains_temperature"] and data["contains_bearing"]:
        return "建议立即进行现场检查；是否停机应依据温度阈值、设备规程及现场人员判断。"
    return "根据设备运行状态和现场规程决定是否停机"
def get_maintenance_priority(data: dict) -> str:
    if data["contains_bearing"] and data['contains_temperature']:
        return "high"
    if data['contains_temperature']:
        return "medium"
    return "low"


def main():
    input_data={
        "question":"工业设备轴承温度异常升高"
    }
    preprocess_chain = RunnablePassthrough.assign(
        normalized_question=RunnableLambda(normalize_question),
        question_length=RunnableLambda(get_question_length),
        contains_temperature=RunnableLambda(contains_temperature),
        contains_bearing=RunnableLambda(contains_bearing)
    )
    analysis_parallel = RunnableParallel(
        cause=RunnableLambda(analyze_cause),
        risk=RunnableLambda(analyze_risk),
        maintenance=RunnableLambda(generate_maintenance_advice),
        maintenance_priority=RunnableLambda(get_maintenance_priority),
        stop_advice=RunnableLambda(generate_stop_advice)

    )
#把并行结果添加回原始数据
    chain = preprocess_chain | RunnablePassthrough.assign(analysis=analysis_parallel)

    result = chain.invoke(input_data)

    print("\n========== 原始输入 ==========")
    print(input_data)

    print("\n========== 完整处理结果 ==========")
    print(result)

    print("\n========== 基础处理结果 ==========")
    print("原始问题：", result["question"])
    print("标准化问题：", result["normalized_question"])
    print("问题长度：", result["question_length"])
    print("包含温度：", result["contains_temperature"])
    print("包含轴承：", result["contains_bearing"])

    print("\n========== 并行分析结果 ==========")
    for key, value in result["analysis"].items():
        print(f"{key}：{value}")


if __name__ == "__main__":
    main()