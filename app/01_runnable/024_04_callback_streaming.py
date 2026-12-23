"""
    Callback 和 Streaming 结合
    -

"""
from typing import Any
from uuid import UUID

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import BaseMessage
from langchain_deepseek import ChatDeepSeek
from langchain_core.callbacks import BaseCallbackHandler

class StreamCallback(BaseCallbackHandler):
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
        print("\n[Callback] 模型开始生成")

    def on_llm_new_token(self, token, **kwargs):
        print(token, end="", flush=True)

    def on_llm_end(self, response, **kwargs):
        print("\n\n[Callback] 模型生成结束")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, streaming=True, extra_body={"thinking":{"type":"disabled"}})
callback = StreamCallback()
response = model.invoke(
    "请用简洁的语言介绍工业设备轴承的三个主要作用。",
    config={"callbacks": [callback]},
)

print("\n\n完整模型回答：")
print(response.content)