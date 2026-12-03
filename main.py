import os
from fastapi import FastAPI
from src.chat.chat import chat_router

app = FastAPI(
    title="入门",
    description="一个最小可运行的LangChain",
    version="1.0.0",
    swagger_ui_parameters={
        "swagger_js_url": "https://cdn.bootcdn.net/ajax/libs/swagger-ui/5.17.14/swagger-ui-bundle.min.js",
        "swagger_css_url": "https://cdn.bootcdn.net/ajax/libs/swagger-ui/5.17.14/swagger-ui.min.css",
        "swagger_favicon_url": "https://cdn.bootcdn.net/ajax/libs/swagger-ui/5.17.14/favicon-32x32.png",
    })
app.include_router(chat_router)

@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}
