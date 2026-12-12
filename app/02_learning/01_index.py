import os
from pathlib import Path

from dotenv import load_dotenv
#Path(__file__).with_name('.env')
load_dotenv()

from langchain_core.messages import HumanMessage,SystemMessage
from langchain_deepseek import ChatDeepSeek
if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("缺少 DEEPSEEK_API_KEY，请检查项目根目录的 .env。")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})


def main() -> None:
    messages = [
        SystemMessage(content="你是前端开发导师。请用中文和两句话回答。"),
        HumanMessage(content="用第一次学前端的人能懂的话解释 HTTP 404。"),
    ]
    reply = model.invoke(messages)
    # 回复是消息对象。文本和用量元数据是不同字段。
    print("回复类型", type(reply).__name__)
    print("回复内容", reply.content)
    print("Token 用量", reply.usage_metadata)


if __name__ == "__main__":
    main()