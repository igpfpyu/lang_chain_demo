"""
    Runnable Passthrough assign
        保留原始输入、同时给数据增加新的字段
        基本结构
        chain = RunnablePassthrough.assign(新字段名称=Runnablelambda(处理函数), 新字段名称=Runnablelambda(处理函数))
        如：
        chain = RunnablePassthrough.assign(normalized_question=RunnableLambda(lambda data:data['question'].strip())
"""

from langchain_core.runnables import RunnableLambda, RunnablePassthrough

def normailze_question(data:dict) -> str:
    return data["question"].strip()

def get_question_length(data:dict) -> int:
    question=data['question'].strip()
    return len(question)

def contains_vibration(data:dict) -> bool:
    question= data['question'].strip()
    keywords= ['振动', '抖动', '震动']
    return any(keyword in question for keyword in keywords)

def main():
    input_data = {
        "question": "工业设备轴承温度异常升高",
    }

    chain = RunnablePassthrough.assign(
        normalized_question=RunnableLambda(normailze_question),
        question_length=RunnableLambda(get_question_length),
        contains_vibration=RunnableLambda(contains_vibration)
    )
    result = chain.invoke(input_data)
    # 4. 输出结果
    print("\n========== 原始输入 ==========")
    print(input_data)

    print("\n========== assign 处理结果 ==========")
    print(result)

    print("\n========== 单独读取字段 ==========")
    print("原始问题：", result["question"])
    print("标准化问题：", result["normalized_question"])
    print("问题长度：", result["question_length"])
    print("是否包含振动关键词：", result["contains_vibration"])


if __name__ == "__main__":
    main()


