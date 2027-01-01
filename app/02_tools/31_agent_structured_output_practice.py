"""
    用户输入设备编号和运行数据，Agent 返回符合Schema的设备分析报告，如果输出不符合要求，则由 Langchain处理校验错误

"""
from typing import Literal
from app.config.llm import get_model
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field, StrictBool


class DeviceReport(BaseModel):
    device_id:str = Field(description="设备 ID")
    temperature:float | None = Field(description="轴承温度，单位为摄氏度；未提供时填写 None")
    risk_level:Literal["low","medium", "high", "unknown"] = Field(description="设备风险等级，只允许指定的四种值")
    maintenance_required:StrictBool = Field(description="是否需要维护，必须返回布尔值")
    suggestion:str = Field(description="设备维护建议")

agent = create_agent(
    model=get_model(),
    tools=[],
    system_prompt=(
        "你是工业设备运维分析助手。"
        "请根据用户提供的设备信息生成结构化分析报告。"
        "不得编造设备编号和测量数据。"
        "没有提供轴承温度时，temperature 填写 None。"
        "无法判断风险等级时，risk_level 填写 unknown。"
        "risk_level 只能使用 low、medium、high、unknown。"
        "maintenance_required 必须是布尔值。"
        "维护建议应根据已知数据给出，不得编造维修记录。"
    ),
    response_format=ToolStrategy(schema=DeviceReport, handle_errors=True)
)

def main() -> None:
    question = (
        "M001 设备轴承温度为 85℃，"
        "近期出现异常振动，请分析设备运行情况。"
    )
    try:
        result = agent.invoke({"messages":[{"role":"user", "content":question}]})
        report:DeviceReport = result["structured_response"]

        print("\n设备分析报告")
        print("-" * 40)

        print("设备编号：", report.device_id)
        print("轴承温度：", report.temperature)
        print("风险等级：", report.risk_level)
        print("是否需要维护：", report.maintenance_required)
        print("维护建议：", report.suggestion)

        print("\n结构化字典：")
        print(report.model_dump())

        print("\n执行过程")
        print("消息数量：", len(result["messages"]))

        for message in result["messages"]:
            print(
                type(message).__name__,
                getattr(message, "name", None),
                getattr(message, "content", "")[:150]
            )

    except Exception as e:
        print("Agent 执行失败：", type(e).__name__, str(e))

if __name__ == "__main__":
    main()