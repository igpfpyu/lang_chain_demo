"""
    Agent 结构化输出(structured output)
    - Schema                定义结果必须有哪些字段、字段类型和约束
    - response_format       告诉 Agent 按指定结构返回结果
    - ProviderStrategy 与 ToolStrategy 两种结构化输出实现策略
        - ToolStrategy      使用工具调用生成结构化数据
            - ToolStrategy(schema=DeviceReport, tool_message_content=None, handle_errors=True)
                - schema Pydantic 类、TypedDict类      定义输出结构
                - tool_message_content:str | None  自定义结构化输出工具返回的消息内容
                - handle_errors:bool | str | 异常类型或回调 控制结构输出错误的处理方式; Ture 表示发生格式或校验错误时，框架会将错误反馈给模型，尝试重新生成，而不是简单地立即终止
        - ProviderStrategy  使用模型提供商原生结构化输出
            - LangChain 将 Schema 转换为提供商支持的结构化输出配置
            - 模型按照提供商的原生格式约束生成结果
            - LangChain 解析并校验结果
    - structured_response   从 Agent 最终结果中获取结构化数据
    - 异常与校验              模型输出不符合 Schema 时如何处理

"""
from typing import Literal
from app.config.llm import get_model
from langchain.agents import create_agent
from pydantic import BaseModel,Field
from langchain.agents.structured_output import ToolStrategy


class DeviceReport(BaseModel):
    """工业设备运行分析报告我"""
    device_id:str = Field(description="设备编号")
    temperature:float = Field(description="轴承温度，单位为摄氏度")
    risk_level:Literal["low", "medium", "high", "unknown"]=Field(description="设备风险等级")
    suggestion:str = Field(description="设备维护建议")
    maintenance_required:bool=Field(description="是否需要进行设备维护")

# response_format Schema 或策略对象，指定结构化输出格式

agent = create_agent(
    model=get_model(),
    tools=[],
    system_prompt=(
        "你是工业设备运维分析助手。"
        "请根据用户提供的数据生成设备分析报告。"
        "不得编造用户没有提供的设备编号和温度。"
        "如果无法判断风险等级，使用 unknown。"
    ),
    response_format=ToolStrategy(DeviceReport, handle_errors=True)
)

def main() -> None:
    try:
        result = agent.invoke({"messages":{"role":"user", "content":"分析 M001 设备"}})
        report = result['structured_response']
        print("设备分析报告：")
        print("设备编号：", report.device_id)
        print("轴承温度：", report.temperature)
        print("风险等级：", report.risk_level)
        print("维护建议：", report.suggestion)
        print("维护建议：", report.maintenance_required)

        print("\n完整字典：")
        print(report.model_dump())
        print("\nAgent 消息数量：", len(result['messages']))
    except Exception as e:
        print("Agent执行失败", e)

if __name__ == "__main__":
    main()