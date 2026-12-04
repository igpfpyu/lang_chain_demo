import os
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_deepseek import ChatDeepSeek

from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
app = FastAPI(
    title="langchain_learning",
    description="langchain_learning",
    version="0.0.1",
    swagger_ui_parameters={
        "swagger_js_url": "https://cdn.bootcdn.net/ajax/libs/swagger-ui/5.17.14/swagger-ui-bundle.min.js",
        "swagger_css_url": "https://cdn.bootcdn.net/ajax/libs/swagger-ui/5.17.14/swagger-ui.min.css",
        "swagger_favicon_url": "https://cdn.bootcdn.net/ajax/libs/swagger-ui/5.17.14/favicon-32x32.png",
    })



@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}

def main():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY not set")
    model = ChatDeepSeek(
        # api_key=api_key,
        model="deepseek-flash",
        temperature=0.7,
        timeout=30,
        max_retries=2
    )
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
                你是一名资深工业数据架构师，
                擅长工业数据集成、设备管理和工业知识图谱。
                你的回答要求：
                1. 使用通俗易懂的中文。
                2. 尽量使用实际工业案例解释。
                3. 回答内容分点组织。
                4. 不确定的信息不要随意编造。
                5. 回答一点点数据就可以了， 我是在学习。
            """
        ),(
            "human",
            "请从{industry}行业的角度，解释一下什么是{topic}"
        )
    ])
    topic = "工业物联网"
    prompt_value = prompt.invoke({"topic": topic, "industry":"制造业"})
    # print("生成的Prompt 消息：")
    # print(prompt_value.to_messages())
    response = model.invoke(prompt_value)
    # response = model.invoke("你好，请介绍一下你自己。")
    print("Deepseek 回答：")
    print(response.content)

if __name__ == "__main__":
    main()