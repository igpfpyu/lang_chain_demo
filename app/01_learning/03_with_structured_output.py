from dotenv import load_dotenv
load_dotenv()

from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek



class DeviceFault(BaseModel):
    fault_type:str = Field(description="设备故障类型、例如轴承故障、机械不平衡")
    severity:Literal['low', 'medium', 'high'] = Field(description="故障严重程度，只能是 low、medium、high")
    suggestion:str = Field(description="针对该故障的维修建议")


def main():
    prompt=ChatPromptTemplate([
        (
            "system",
            """
            你是一名工业设备故障诊断专家。
            请根据用户描述分析设备故障。
            请认真判断故障类型、严重程度，并提供维修建议。
            """
        ),
        ("human", "{question}")
    ])
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

    structured_model= model.with_structured_output(DeviceFault, method="function_calling")
    chain = prompt | structured_model

    result = chain.invoke({"question":"工业设备运行时出现异常振动"})

    # 8. 输出结构化结果
    print("故障分析结果：")
    print(result)

    print("故障类型：", result.fault_type)
    print("严重程度：", result.severity)
    print("维修建议：", result.suggestion)

if __name__ == "__main__":
    main()