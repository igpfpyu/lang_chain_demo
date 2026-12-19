"""
    Callback 与 LCEL 的整合
    多个 runnable 会触发多次

    Callback 监听异常，并不会自动让程序恢复运行。真正捕获异常并决定后续处理的是 try/except 或其他错误处理机制。
"""
import time
from typing import Any
from uuid import UUID
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import BaseMessage
from langchain_deepseek import ChatDeepSeek
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


class MonitorCallback(BaseCallbackHandler):
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs) -> Any:
        print("\non_chain_start[Chain开始]")
        print(f"run_id: {run_id}")
        print(f"parent_run_id: {parent_run_id}")
        print(f"inputs: {inputs}")

    def on_chain_end(self, outputs, *, run_id, parent_run_id, **kwargs):
        print("\non_chain_end[Chain结束]")
        print(f"run_id: {run_id}")
        print(f"parent_run_id: {parent_run_id}")
        print(f"outputs: {outputs}")
    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        print("\non_chat_model_start[模型开始]")
        print(f"run_id: {run_id}")
        print(f"parent_run_id: {parent_run_id}")
    def on_llm_end(self, outputs, *, run_id, parent_run_id, **kwargs):
        print("\n[模型结束]")
        print(f"run_id: {run_id}")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

prompt =ChatPromptTemplate([
    ("system", "你是一个工业设备知识助手。一句话回答"),
    ("human", "{question}")
])
chain = prompt | model | StrOutputParser()
callback = MonitorCallback()

result = chain.invoke( {"question": "简要介绍工业设备轴承的作用。"}, config={"callbacks":[callback]})
print("\n最终回答：")
print(result)