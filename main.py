from fastapi import FastAPI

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
