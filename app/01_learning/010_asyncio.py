import asyncio
from langchain_core.runnables import RunnableLambda

def analyze_device(data:dict) -> dict:
    question = data['question']
    return {
        "question": question,
        "result":f"已收到设备问题：{question}"
    }

def get_risk_level(data:dict) -> str:
    question = data['question']
    if "异常振动" in question:
        return "高风险"
    elif "温度" in question:
        return "中风险"
    else:
        return "低风险"


analyze_chain = RunnableLambda(analyze_device)

async def main():
    single_input ={
        "question":"设备运行时出现异常振动"
    }
    invoke_result = await analyze_chain.ainvoke(single_input)
    print(invoke_result)