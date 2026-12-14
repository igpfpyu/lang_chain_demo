"""
    PydanticOutputParser 解析模型文本
    有两个用途：
        - 调用前：从 Pydantic 类生成格式说明，把说明加进 Prompt，告诉模型要输出哪些字段。
        - 调用后，读取回复里的 JSON，用同一个 Pydantic 类验证数据并生成对象
    parser.get_format_instructions() -	生成一段包含 JSON schema 的格式说明。返回字符串。

    with_structured_output和 pydantic的区别在于：前者利用模型原生的结构化输出能力，后者则依赖提示词约束加事后文本解析。对于支持原生结构化输出的模型
    with_structured-output是首选方案：直接绑定在聊天模型上，通过模型提供商的原生能力（如函数调用、JSON模式）来强制输出符合schema。模型在生成时就被引导去调用一个结构化工具，而非自由输出文本

"""
import os
from typing import Literal
from dotenv import load_dotenv
load_dotenv()

from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("Please set DEEPSEEK_API_KEY environment variable")


class FrontendIssue(BaseModel):
    issue_id:Literal["network", "rendering", "state", "routing", "unknown"]
    summary:str
    affected_component:str | None = None
    possible_causes:list[str]

def main() -> None:
    parser = PydanticOutputParser(pydantic_object=FrontendIssue)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是前端故障分析助手。根据报告填写故障字段。"
            "没有明确的受影响组件时填 null，无法推断原因时填空列表。\n"
            "{format_instructions}",
        ),
        ("human", "{report}")
    ]).partial(format_instructions=parser.get_format_instructions()) # 	生成一段包含 JSON schema 的格式说明。返回字符串。
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.2, extra_body={"thinking":{"type":"disabled"}})
    chain = prompt | model | parser
    report = "提交注册表单后，请求返回 504，页面一直显示加载中。"

    try:
        issue = chain.invoke({"report":report})
    except OutputParserException as exc: # 	LangChain 解析失败时抛出的异常，例如缺少必填字段。
        print(f"解析失败：{exc}")
        return

    print("返回类型", type(issue).__name__)
    print(issue.model_dump_json(indent=2))


if __name__ == "__main__":
    main()