"""
    学习 Callback 的忽略控制
    - ignore 忽略 LLM事件
    - ignore_chat_model 忽略Chat Model事件
    - ignore_chain  忽略 Chain 事件
    这些属性属于 BaseCallbackHandler，默认都是False
"""

import time
from uuid import UUID
from typing import Any
from dotenv import load_dotenv
load_dotenv()
from langchain_core.messages import BaseMessage
from langchain_deepseek import ChatDeepSeek
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import LLMResult

class MonitorCallback(BaseCallbackHandler):
    def __init__(self):
        self.start_times = {}

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):
        self.start_times[run_id] = time.perf_counter()
        print("\n[Chain] 开始运行")

    def on_chain_end(
        self, outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any
    ):
        start_time = self.start_times.pop(run_id)
        if start_time:
            elapsed = time.perf_counter() - start_time
            print(f"\n[Chain] 运行结束，耗时：{elapsed:.2f} 秒")
    #模型开始
    def on_chat_model_start(
            self,
            serialized: dict[str, Any],
            messages: list[list[BaseMessage]],
            *,
            run_id: UUID,
            parent_run_id: UUID | None = None,
            tags: list[str] | None = None,
            metadata: dict[str, Any] | None = None,
            **kwargs: Any,
    ):
        self.start_times[run_id] = time.perf_counter()
        print("\n[模型] 开始生成")

    #实时输出
    def on_llm_new_token(self, token, **kwargs):
        print(token, end="", flush=True)

    #模型结束
    def on_llm_end(
            self,
            response: LLMResult,
            *,
            run_id: UUID,
            parent_run_id: UUID | None = None,
            tags: list[str] | None = None,
            **kwargs: Any,
    ):
        start_time = self.start_times.pop(run_id, None)
        if start_time is not None:
            elapsed = time.perf_counter() - start_time
            print(f"\n[模型] 生成结束，耗时：{elapsed:.2f} 秒")
        message = response.generations[0][0].message
        usage = message.usage_metadata
        if usage:
            print(f"[Token] 输入：{usage['input_tokens']}")
            print(f"[Token] 输出：{usage['output_tokens']}")
            print(f"[Token] 总计：{usage['total_tokens']}")
        else:
            print("[Token] 未获取到使用量")
    # chain 异常
    def on_chain_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self.start_times.pop(run_id, None)
        print(f"\n[Chain异常] {error}")
    # 模型异常
    def on_llm_error(self, error, *, run_id, parent_run_id=None, **kwargs):
        self.start_times.pop(run_id, None)
        print(f"\n[模型异常] {error}")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
# 创建 Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个工业设备知识助手。回答应准确、简洁，不得编造设备测量数据。"),
    ("human", "{question}"),
])
chain = prompt | model | StrOutputParser()
callback = MonitorCallback()

try:
    response = chain.invoke({"question":"工业设备轴承温度达到85℃，应该如何排查？"}, config={"callbacks":[callback]})
    print("\n\n最终回答：")
    print(response)
except Exception as e:
    print(f"\n 主程序捕获异常 {e}")

print("剩余计时记录数量：", len(callback.start_times))