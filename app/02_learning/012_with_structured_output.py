"""
    with_structured_output
    模型一般返回自然语言，程序还得从这段文字里猜字段或解析JSON
        with_structured_output(FrontendIssue)会把Schema提供给模型，并将模型结果转换成经过校验的 FrontendIssue 对象
        这样下游代码能用 issue.issue_type 读取分类， 而不是继续切割一段文字。结构校验保证字段形状符合约定，
        不保证模型给出的原因在事实层面一定正确。
    让模型按 pydantic schema 输出
    参数：method - 强制模型输出结构化数据的具体技术路径
            - json_schema:通常为首选 / 默认
            - function_calling(或 tool_calling) 强制触发工具调用来间接获取结构化输出
            - json_mode 仅要求模型输出合法的JSON字符串，但不保证该 JSON 符合你特定的Schema的结构
    with_structured_output和 pydantic的区别在于：前者利用模型原生的结构化输出能力，后者则依赖提示词约束加事后文本解析。对于支持原生结构化输出的模型
    with_structured-output是首选方案：直接绑定在聊天模型上，通过模型提供商的原生能力（如函数调用、JSON模式）来强制输出符合schema。模型在生成时就被引导去调用一个结构化工具，而非自由输出文本
"""
import os
from dotenv import load_dotenv
load_dotenv()

from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel, Field

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

class FrontendIssue(BaseModel):
    issue_type:Literal["network", "rendering", "state", "routing", "unknown"]=Field(description="故障所属类别")
    summary:str = Field(description="用一句话概括用户遇到的问题")
    affected_component:str | None = Field(default=None,description="受影响的前端组件。报告未提及组件时使用Null")
    possible_causes:list[str] = Field(description="一到三个可能原因")

def main() -> None:
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是前端故障分析助手。根据用户报告判断故障类型，"
            "提取摘要、受影响组件和可能原因。只填写有报告依据的内容。",
        ),
        ("human", "{report}"),
    ])


    structured_model = model.with_structured_output(FrontendIssue, method="function_calling")
    chain = prompt | structured_model
    report = (
        "点击用户列表的下一页后，地址栏已经变成 /users?page=2，"
        "但页面还显示第一页的数据。刷新后第二页数据又正常显示。"
    )
    issue = chain.invoke({"report":report})
    print("返回类型：", type(issue).__name__)
    print(issue.model_dump_json(indent=2))

if __name__ == "__main__":
    main()