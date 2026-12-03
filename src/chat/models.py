from pydantic import BaseModel

class ChatRequest(BaseModel):
    """
        这个类描述 POST / Chat 接口期望收到的 JSON 格式
        例前端发送：{"question":"什么是微数据库？“}
        FastAPI 会自动做校验：如果缺少question字段，
        会直接返回422错误，不需要你手动写 if 判断
    """
    question:str