"""
    extra="forbid"

    ConfigDict
    - extra:控制如何处理未定义字段
        - forbid:出现额外字段时直接报错
        - allow:允许额外字段
        - ignore 忽略额外字段，默认行为
    * 只能禁止额外字段，不能代替权限校验，也不能防止恶意调用本身，真正的权限判断仍然要在工具函数内部执行

"""
from pydantic import BaseModel, Field, ConfigDict


class DeviceQueryInput(BaseModel):
    # 禁止传入未定义的参数
    model_config = ConfigDict(extra="forbid")
    device_id: str = Field(min_length=4, max_length=4,pattern=r"^M\d{3}$")