"""
    导步执行方法
    ainvoke()异步执行一次任务
    abatch()异步批量执行任务
    astream()异步流式获取结果

    asyncio.gather(a, b)
    并发等待
"""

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
risk_chain = RunnableLambda(get_risk_level)

async def main():
    single_input ={
        "question":"设备运行时出现异常振动"
    }
    invoke_result = await analyze_chain.ainvoke(single_input)
    risk_result = await risk_chain.ainvoke(single_input)
    # invoke_result, risk_result = await asyncio.gather(analyze_chain.ainvoke(single_input), risk_chain.ainvoke(single_input)) #并发等待
    print("\n========== ainvoke ==========")
    print(invoke_result)
    print(risk_result)

    batch_inputs = [
        {"question": "设备运行时出现异常振动"},
        {"question": "电机温度持续升高"},
        {"question": "轴承运行时出现异响"},
    ]

    batch_result = await analyze_chain.abatch(batch_inputs)
    batch_risk_result = await risk_chain.abatch(batch_inputs)
    print("\n========== abatch ==========")
    for item in batch_result:
        print(item)

    print("\n========== abatch risk ==========")
    for item in batch_risk_result:
        print(item)

    stream_input = {
        "question":"设备运行时出现异常振动"
    }

    print("\n========== astream ==========")
    async for chunk in analyze_chain.astream(stream_input):
        print('chunk:', chunk)

    print("\n========== astream risk ==========")
    async for chunk in risk_chain.astream(stream_input):
        print("chunk:", chunk)

if __name__ == "__main__":
    asyncio.run(main())