"""
    结构化输出的失败处理
    之前学过的 RunnableBranch 和 include_raw = True，让前端故障分析助手能够根据解析结果自动选择处理方式。
"""

import os
from dotenv import load_dotenv
load_dotenv()

from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_deepseek import ChatDeepSeek
from openai import APIError
from pydantic import BaseModel, Field

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("Please set the DEEPSEEK_API_KEY environment variable")

class FrontendIssue(BaseModel):
    category:Literal["network", "state", "unknown"] = Field(description="故障分类")
    summary:str = Field(description="故障摘要")

def handle_success(result:dict) -> dict:
    return {
        "success":True,
        "data":result['parsed'].model_dump(),
        "message":"分析成功"
    }
def handle_error(result:dict) -> dict:
    print('解析异常', type(result['parsing_error']).__name__)
    return {
        "success":False,
        "data":None,
        "message":"结果格式错误"
    }
def handle_empty(result:dict) -> dict:
    print('原始消息类型', type(result['raw']).__name__)
    return {
        "success":False,
        "data":None,
        "message":"未获取到分析结果"
    }

def main() -> None:
    prompt= ChatPromptTemplate.from_messages([
        ("system", "你是前端故障分析助手，请对问题进行分类并总结。"),
        ("human", "{report}"),
    ])
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
    structured_model = model.with_structured_output(FrontendIssue, method="function_calling", include_raw=True)
    handler = RunnableBranch(
        (lambda x: x['parsed'] is not None, RunnableLambda(handle_success)),
        (lambda x: x['parsed'] is not None, RunnableLambda(handle_error)),
        RunnableLambda(handle_empty)
    )
    chain = prompt | structured_model | handler

    try:
        result = chain.invoke({"report":"提交表单后接口返回504"})
    except APIError as e:
        print("模型请求异常", type(e).__name__)
        result = {
            "success":False,
            "data":None,
            "message":"模型服务异常"
        }
    print("result", result)

if __name__ == "__main__":
    main()