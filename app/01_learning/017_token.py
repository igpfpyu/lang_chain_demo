from dotenv import load_dotenv
load_dotenv()
from langchain_deepseek import ChatDeepSeek

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})

response = model.invoke("请简单介绍异常振动的觉原因！")
print(response.content)
# 查看Token 使用统计 input_tokens：输入Token数量，output_tokens：输出 Token 数量， total_tokens：总 Token 数量
print(response.usage_metadata)