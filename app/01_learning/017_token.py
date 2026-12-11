"""
    # response = model.invoke("请简单介绍异常振动的觉原因！")
    # print(response.content)
    # 查看Token 使用统计 input_tokens：输入Token数量，output_tokens：输出 Token 数量， total_tokens：总 Token 数量
    # print(response.usage_metadata)
    len(text) 计算的是字符串的字符数量，而 Token 是模型分词器切分后的文本单位。
"""
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_deepseek import ChatDeepSeek

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError("未找到 DEEPSEEK_API_KEY")

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})


def main():
    response = model.invoke("请简单介绍异常振动的觉原因！")
    print(f"模型回答：{response.content}")
    print(f"Token 使用统计：{response.usage_metadata}")
    print("\n")

    usage = response.usage_metadata or {}

    print(f"输入 Token：{usage.get('input_tokens')}")
    print(f"输出 Token：{usage.get('output_tokens')}")
    print(f"总 Token：{usage.get('total_tokens')}")

if __name__ == "__main__":
    main()