import os
import json
from typing import Literal
from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


load_dotenv()


class DeviceFault(BaseModel):
    """
       定义工业设备故障分析结果的数据结构。
       DeepSeek 返回的数据需要符合这个结构。
    """
    device_name:str = Field(description="发生故障的工业设备名称")
    fault_type:str = Field(description="设备发生的故障类型")
    risk_level:Literal['low', 'medium', 'high'] = Field(description="故障风险等级，只能是 low、medium 或 high")
    suggestion:str = Field(description="针对当前故障给出的处理建议")
    confidence:float = Field(description="故障分析的置信度，范围为0～1")

def main():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY not set")
    model = ChatDeepSeek(
        model="deepseek-flash",
        temperature=0.7,
        timeout=30,
        max_retries=2,
        # DeepSeek 默认开启思考模式。
        # 本课先关闭思考模式，以便 temperature 参数生效，
        # 同时使用 JSON 输出进行结构化数据练习。
        extra_body={
            "thinking":{
                "type":"disabled"
            }
        }
    )
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
                你是一名资深工业设备故障分析专家，
                请根据用户提供的设备运行信息进行故障分析。
                必须以 JSON 格式返回结果。
                
                返回字段必须包括：
                1. device_name：设备名称
                2. fault_type：故障类型
                3. risk_level：风险等级
                4. suggestion：处理建议
                5. confidence：置信度

                risk_level 只能使用以下值：
                low、medium、high。
                
                不要输出 JSON 以外的解释性文字。
                如果信息不足，不要编造故障事实，
                应在建议中说明需要进一步检查。
            """
        ),
        ("human", "设备运行信息：{device_info}")
    ])
    # 将普通模型包装成结构化输出模型
    # DeviceFault 是我们第一步定义的 Pydantic 数据模型
    structured_model = model.with_structured_output(
        DeviceFault,
        #使用 DeepSeek 的 JSON Output 模式
        method="json_mode",
        # 同时保留原始模型响应，方便查看 Token 使用情况
        include_raw=True
    )
    device_info = """
        设备名称：工业水泵
        运行状态：运行过程中出现异常振动
        轴承温度：85摄氏度
        正常轴承温度：45摄氏度
        设备已经连续运行 720 小时。
    """
    prompt_value = prompt.invoke({"device_info":device_info})
    print("正在分析工业设备故障，请稍候...")
    # print("生成的Prompt 消息：")
    # print(prompt_value.to_messages())
    result = structured_model.invoke(prompt_value)

    parsing_error = result["parsing_error"]

    if parsing_error is not None:
        raise RuntimeError(f"模型结构化输入解析失败：{parsing_error}")

    fault = result["parsed"]

    print("\n设备故障分析结果：")

    fault_data=fault.model_dump()

    json_result = json.dumps(fault_data, ensure_ascii=False, indent=2)
    print("json_result:", json_result)
    raw_message = result["raw"]
    usage = raw_message.usage_metadata
    print("\nToken 使用情况：")
    if usage:
        print(f"输入 Token：{usage['input_tokens']}")
        print(f"输出 Token：{usage['output_tokens']}")
        print(f"总计 Token：{usage['total_tokens']}")
    else:
        print("当前响应没有提供 Token 使用统计信息")

    # response = model.invoke(result)
    # response = model.invoke("你好，请介绍一下你自己。")
    # print("Deepseek 回答：")
    # print(response.content)

if __name__ == "__main__":
    main()