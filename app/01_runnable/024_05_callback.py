from dotenv import load_dotenv
load_dotenv()
from langchain_deepseek import ChatDeepSeek
from langchain_core.callbacks import BaseCallbackHandler


class TokenCallback(BaseCallbackHandler):
    def on_llm_end(self, response, **kwargs):
        message = response.generations[0][0].message
        usage = message.usage_metadata

        print("\n【Token统计】")
        if usage:
            print(f"输入 Token：{usage['input_tokens']}")
            print(f"输出 Token：{usage['output_tokens']}")
            print(f"总 Token：{usage['total_tokens']}")
        else:
            print("模型没有返回 Token 使用量")


model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
callback = TokenCallback()
result = model.invoke("请一句话介绍介绍工业设备轴承的作用。", config={"callbacks":[callback]})
print("\n模型回答：")
print(result.content)

print("\n直接从 AIMessage 获取 Token：")
print(result.usage_metadata)