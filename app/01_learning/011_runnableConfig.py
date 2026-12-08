"""
    RunnableConfig
    langchain_core提供的运行配置类型，用于控制Runnabler运行行为和运行上下文,配置会向下传递
    不会自动打印出来。它们主要用于回调和追踪系统
    两种配置方式如：
    1、调用时传入config
    result = chain.invoke(
        input_data, #业务数据，告诉Runnable要处理什么
        #运行配置，告诉Runnable本次执行应用携带什么运行信息
        config={
            "run_name": "设备故障分析",
            "tags": ["设备分析", "风险评估"],
            "metadata": {
                "source": "industrial_system"
            }
        }
    )
    2、使用with_config() 会返回一个绑定的配置Runnable，不会直接执行任务。
    configured_chain = chainn.with_config({tags:[],metadata:{}})
    result = configured_chain.invoke(input_data)

    - tags:list[str]                添加运行标签
    - metadata:dict[str, any]       添加运行元数据，用于记录本次任务的附加信息，元数据中的值应当是JSON可序列化的数据
    - callbacks                     设置运行回调，用于监听Runnable的执行过程，如：开始时执行某个操作，结束时执行某个操作
    - run_name:str                  设置本次运行名称
    - max_concurrency:int           限制批量执行的最大并发数量
    - recursion_limit:int           限制递归调用深度
    - configurable:dict[str,Any]    传递可配置参数（动态配置）
    - run_id:UUID                   指定运行ID

"""
from langchain_core.runnables import RunnableLambda

def analyze_device(data:dict) -> dict:
    question = data['question']
    return {
        "question":question,
        "result":f"已收到设备问题：{question}"
    }

analyze_chain = RunnableLambda(analyze_device)

def main():
    input_data={
        "question":"设置运行时出现异常振动"
    }
    result = analyze_chain.invoke(input_data, config={
        "run_name":"设备故障分析",
        "tags":["设备分析", "故障分析"],
        "metadata":{
            "device_id":"DEVICE001",
            "department":"生产车间"
        }})
    print("\n================ 调用时传入 config ==============")
    print(result)

    configured_chain = analyze_chain.with_config({
        "run_name":"设备风险评估",
        "tags":["风险评估","设备监控"]
    })
    configured_result = configured_chain.invoke(input_data)

    print("\n========== with_config ==========")
    print(configured_result)

    batch_inputs = [
        {"question": "设备运行时出现异常振动"},
        {"question": "电机温度持续升高"},
        {"question": "轴承运行时出现异响"},
        {"question": "设备出现异常噪声"},
        {"question": "设备运行速度异常"}
    ]

    batch_result = analyze_chain.batch(batch_inputs, config={"max_concurrency":2})
    print("\n========== max_concurrency ==========")

    for item in batch_result:
        print(item)

if __name__ == "__main__":
    main()