"""
    RunnableSequence
    chain = prompt | model | strOutputParser()
    prompt              接收输入，生成提示词
    model               接收提示词，调用模型
    strOutputParser     接收模型输出，提取字符串
    就是LangChain中用于实现这种顺序执行的 Runnable 组件
    把多个 Runnable 按照指定顺序组合成一个完整的 Runnable

    RunnableSequence(first=step1,middle=[step2, step3],last=step4)
    first: 第一个执行的组件
    middle： 中间执行的组件
    last：最后执行的组件

"""

from langchain_core.runnables import RunnableSequence, RunnableLambda


def normalize_question(data:dict) -> str:
    question = data["question"].strip()
    # return {question}
    return data["question"].strip()

def analyze_question(text:str) -> dict:
    # question = data['question'].strip()
    return {
        "question":text,
        "contains_temperature":"温度" in text,
        "contains_bearing":"轴承" in text
    }

def get_risk_level(data:dict) -> dict:
    if data['contains_bearing'] and data['contains_temperature']:
        risk_level= "high"
    elif data['contains_temperature']:
        risk_level= "medium"
    else:
        risk_level= "low"
    return {
        **data,
        "risk_level":risk_level
    }

def main():
    input_data={
        "question":"   工业设备轴承温度居心叵测这升高"
    }
    step1 = RunnableLambda(normalize_question)
    step2 = RunnableLambda(analyze_question)
    step3 = RunnableLambda(get_risk_level)

    chain = RunnableSequence(first=step1, middle=[step2], last=step3, name="step")
    result = chain.invoke(input_data)


    print("\n========== 原始输入 ==========")
    print(input_data)

    print("\n========== 最终处理结果 ==========")
    print(result)


if __name__ == "__main__":
    main()