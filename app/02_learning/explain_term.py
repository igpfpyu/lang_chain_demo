import os
from dotenv import load_dotenv
load_dotenv()

from langchain.messages import SystemMessage,HumanMessage
from langchain_deepseek import ChatDeepSeek

api_key=os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise SystemExit("缺少 DEEPSEEK_API_KEY，请检查项目根目录的 .env。")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

def main() -> None:
    inp=input("你说:")
    print(f"你说的：{inp}")
    messages=[
        SystemMessage(content="用一句话解释术语，再举一个前端场景的例子"),
        HumanMessage(content=inp.strip())
    ]
    result = model.invoke(messages)

    print('回复类型', type(result).__name__)
    print("回复内容", result.content)
    print('Token 用量', result.usage_metadata)

if __name__ == "__main__":
    main()