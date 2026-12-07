
"""
    RunnableSequence 顺序
        一个接一个执行，前一个输出传给下一个，使用 ｜ 连接
    RunnableParallel 并行
        多个分支同时执行，每个分支接收相同输入，输出字典、使用字典定义分类
    语法
    from langchain_core.runnables import RunnableParallel
    chain = RunnableParallel(
        task_a = chain_a,
        task_b = chain_b,
        task_c = chain_c,
    )
"""
# from dotenv import load_dotenv
# load_dotenv()
# from langchain_deepseek import ChatDeepSeek
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables import RunnableParallel
# def main():
#     model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
#     output_parser = StrOutputParser()
#     # 创建故障原因分析 Prompt
#     cause_prompt = ChatPromptTemplate.from_messages([
#         ("system", "你是一名工业设备故障诊断专家，请分析设备可能出现故障的原因。"),
#         ("human", "设备故障描述：{question}\n请分析可能的故障原因。")
#     ])
#     # 创建风险评估 Prompt
#     risk_prompt =  ChatPromptTemplate.from_messages([
#         ("system", "你是一名工业设备安全评估专家，请分析设备运行风险。" ),
#         ("human", "设备故障描述：{question}\n请评估风险等级，并说明判断依据。")
#     ])
#     # 创建维修建议 Prompt
#     suggestion_prompt = ChatPromptTemplate.from_messages([
#         ("system", "你是一名工业设备维修专家，请提供安全、合理的维修建议。" ),
#         ("human", "设备故障描述：{question}\n请给出排查和维修建议。")
#     ])
#     maintenance_prompt = ChatPromptTemplate.from_messages([
#         ("system", "你是一名工业设备维修专家，请分析设备是否需要立即停机."),
#         ("human", "设备故障描述：{question}\n专门分析设备是否需要立即停机。")
#     ])
#     cause_chain = cause_prompt | model | output_parser
#     risk_chain = risk_prompt | model | output_parser
#     suggestion_chain= suggestion_prompt | model | output_parser
#     maintenance_chain =  maintenance_prompt| model | output_parser
#
#     parallel_chain = RunnableParallel(cause=cause_chain, risk=risk_chain, suggestion=suggestion_chain, maintenance=maintenance_chain)
#
#     result = parallel_chain.invoke({"question":"工业设备运行时出现异常振动"})
#
#     # 10. 输出三个任务的结果
#     print("\n========== 故障原因分析 ==========")
#     print(result["cause"])
#
#     print("\n========== 风险评估 ==========")
#     print(result["risk"])
#
#     print("\n========== 维修建议 ==========")
#     print(result["suggestion"])
#     print("\n========== 停机状态 ==========")
#     print(result["maintenance"])
from langchain_core.runnables import RunnableParallel, RunnableLambda

def get_length(text:str) -> int:
    return  len(text.strip())

def get_uppercase(text:str) -> str:
    return text.upper()

def get_description(text:str) -> str:
    return f"收到：{text}"

def main():
    parallel = RunnableParallel(
        steps={
            "length":RunnableLambda(get_length),
            "uppercase":RunnableLambda(get_uppercase),
            "description":RunnableLambda(get_description)
        }
    )
    result = parallel.invoke("Hello")
    print("result:", result)
    result2 = parallel.invoke("I am learning langchain")
    print('result2:', result2)


if __name__ == "__main__":
    main()