from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Literal
load_dotenv()
class DeviceFault(BaseModel):
    # 故障类型
    fault_type: str = Field(
        description="设备故障类型"
    )

    # 故障严重程度，只允许三个枚举值
    severity: Literal["low", "medium", "high"] = Field(
        description="故障严重程度：low低风险、medium中风险、high高风险"
    )

    # 维修建议
    suggestion: str = Field(
        description="设备故障维修建议"
    )
def main():
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            你是一名工业设备故障诊断专家。
            请根据用户描述分析设备故障，并严格按照以下 JSON 结构返回结果。
            必须使用以下三个英文字段名称，不允许使用中文字段名称：
            {{
                "fault_type": "设备故障类型",
                "severity": "low",
                "suggestion": "维修建议"
            }}
            字段要求：
            1. fault_type：
               字符串，描述设备故障类型。
            2. severity：
               字符串，只允许以下三个值：
               - low：低风险
               - medium：中风险
               - high：高风险
               如果判断为中高风险，统一使用 high。
            3. suggestion：
               字符串，提供具体的维修建议。
            特别注意：
            - 必须返回全部三个字段。
            - 字段名称必须与上述英文名称完全一致。
            - 不允许使用中文字段名称。
            - 不允许增加其他字段。
            - 不要返回 Markdown 代码块。
            - 不要添加 JSON 以外的解释文字。
            """
        ),
        ("human", "{question}")
    ])
    model =ChatDeepSeek(model="deepseek-flash", temperature=0.3)
    structured_model = model.with_structured_output(DeviceFault, method="json_mode")
    chain = prompt | structured_model
    result = chain.invoke({"question":"工业设备运行时出现异常振动"})

    print("AI 回答：")
    print(result)

    print("\n故障类型：", result.fault_type)
    print("故障等级：", result.severity)
    print("维修建议：", result.suggestion)

    # 7. 输出 JSON
    print("\nJSON 数据：")
    print(result.model_dump_json(indent=2))

if __name__ == "__main__":
    main()