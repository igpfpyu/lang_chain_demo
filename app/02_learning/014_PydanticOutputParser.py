"""
    检查结构化输出的原始结果和解析错误
    学习目标：
        给前端故障分析链添加 include_raw = True,观察模型原始回复、解析后的 Pydantic 对象以及解析错误。
        再对照PydanticOutputParser，看两方式的失败结果有什么区别
        include_raw有三个键的字典：
            - raw 模型返回的原始AIMessage，苦命可能包含tool_calls、用量等信息
            - parsed 成功时的Pydantic对象
            - parsing_error 结构化结果解析失败时的异常对象。
"""

import os
from typing import Literal
from dotenv import load_dotenv
load_dotenv()

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel, Field


if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

class FrontendIssue(BaseModel):
    issue_type:Literal["network", "rendering", "state", "routing", "unknown"] = Field(description="故障所属类别")
    summary:str = Field(description="用一句话概括用户遇到的问题")
    affected_component:str | None= Field(default=None, description="受影响的前端组件，没有明确提及时为Null")
    possible_causes:list[str] = Field(description="可能原因列表")

def main() -> None:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端故障分析助手。按给定 schema 提取故障信息。"),
        ("human", "{report}"),
    ])
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, timeout=30, extra_body={"thinking":{"type":"disabled"}})

    structured_model = model.with_structured_output(FrontendIssue, method="function_calling", include_raw=True)
    chain =prompt | structured_model
    report = (
        "用户列表切换到第二页后，地址栏显示 page=2，"
        "但列表仍显示第一页数据。刷新后数据正常。"
    )
    result = chain.invoke({"report":report})
    print("原始消息类型", type(result["raw"]).__name__)
    print("解析结果类型", type(result["parsed"]).__name__)
    print("解析错误", result["parsing_error"])

    if result['parsed'] is not None:
        print(result["parsed"].model_dump_json(indent=2))

    parser = PydanticOutputParser(pydantic_object=FrontendIssue)
    invalid_json= (
        '{"issue_type": "database", "summary": "请求失败", '
        '"possible_causes": []}'
    )
    try:
        parser.parse(invalid_json)
    except OutputParserException as error:
        print("文本解析器捕获到", type(error).__name__)

if __name__ == "__main__":
    main()

