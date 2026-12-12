"""

    ChatPromptTemplate - 组装消息
    角色、顺序和文字规则定义在一处，调用时只传入变化的数据
    from_messages() 保存两条消息模板。andience 出现在系统消息里，term 出现在用户消息里
    to_messages() 将它转成可遍历的消息列表。循环中的 message.type 和 message_content 分别显示角色和文本
    model.invoke
"""

import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek

api_key = os.getenv('DEEPSEEK_API_KEY')

if not api_key:
    raise SystemExit('缺少 DEEPSEEK_API_KEY，请检查项目根目录的 .env。')

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

def main() -> None:
    inp = input('请输入：')
    print('inp:', inp)
    prompt = ChatPromptTemplate([
        ("system", "你是前端导师。用中文解释术语，再举一个面向{audience}的前端例子。"),
        ("human", "请解释 {term}。")
    ])
    prompt_value =prompt.invoke({"audience":"初学者", "term":inp})
    messages = prompt_value.to_messages()
    for message in messages:
        print(f"{message.type}:{message.content}")

    reply = model.invoke(messages)
    print(f"\n模型回复\n{reply.content}")

if __name__ == "__main__":
    main()