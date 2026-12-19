import time
from dotenv import load_dotenv
load_dotenv()
from typing import Any
from uuid import UUID
from langchain_core.messages import BaseMessage
from langchain_deepseek import ChatDeepSeek
from langchain_core.callbacks import BaseCallbackHandler
class MonterCallback(BaseCallbackHandler):
    def __init__(self):
        self.start_times={}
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
    ) -> Any:
        self.start_times[run_id] = time.perf_counter()
        print(f"\n[监控] 模型开始运行，run_id={run_id}")
    def on_llm_end(self, response, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        start_time = self.start_times.pop(run_id, None)
        if start_time is None:
            print(f"\n[监控] 未找到开始时间，run_id={run_id}")
            return
        elapsed = time.perf_counter() - start_time
        print(
            f"\n[监控] 模型运行结束，"
            f"run_id={run_id}，耗时：{elapsed:.2f} 秒"
        )
    def on_llm_error(self, error, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        self.start_times.pop(run_id, None)
        print(f"\n[监控] 模型运行失败，run_id={run_id}")
        print(f"错误信息：{error}")


questions = [
    "简要介绍工业设备轴承的作用。",
    "简要介绍工业设备齿轮的作用。"
]


model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

callback = MonterCallback()
responses = model.batch(questions, config = {"callbacks":[callback]})
print("\n模型回答")
for index, repsonse in enumerate(responses, start=1):
    print(f"\n回答{index}:")
    print(repsonse.content)

print("\n剩余计时记录数量：", len(callback.start_times))