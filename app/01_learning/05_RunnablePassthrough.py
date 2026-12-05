"""
RunnablePassthrough
    1. 让输入数据继续向后传递，可以保留原始输入。
	2. 当后续需要同时使用原始数据和处理后的数据时，可以保留原始输入。
RunnableLambda
    把普通Python函数转换成Runnable，接入LCEL链。
"""
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
# chain = RunnablePassthrough()
# result = chain.invoke({"question":"工业设备运行时出现异常振动"})
# print("result", result)


def process_question(data:dict) -> dict:
    question = data['question'].strip()
    return {
        "original_question":question,
        "normalized_question":question,
        "question_length":len(question)
    }
def get_question_length(data:dict) -> int:
    return data["question_length"]

def main():
    input_data={"question":"工业设备运行时出现异常振动"}

    # 测试一：RunnablePassthrough
    passthrough_chain = RunnablePassthrough()
    passthrough_result=passthrough_chain.invoke(input_data)
    print("\n———————————————————————————————————— 测试一：原样传递 ————————————————————————————————————")
    print("passthrough_result:",passthrough_result)

    #测试二：RunnableLambda
    lambda_chain=RunnableLambda(process_question)
    lambda_result = lambda_chain.invoke(input_data)

    print("\n—————————————————————————————————— 测试二：Python 函数处理 ————————————————————————————————")
    print("lambda_result:", lambda_result)

     # 测试三 组合两个Runnalbe
    combined_chain = (RunnableLambda(process_question) | RunnableLambda(get_question_length))
    combined_result =combined_chain.invoke(input_data)
    print("\n—————————————————————————————————— 测试三： LCEL组合 ————————————————————————————————")
    print("combined_result:", combined_result)

if __name__ == "__main__":
    main()