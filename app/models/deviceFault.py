from typing import Literal
from pydantic import BaseModel, Field

class DeviceFault(BaseModel):
    fault_type: str = Field(description="设备故障类型")
    severity: Literal["low", "medium", "high"] = Field(description="故障严重程度")
    suggestion: str = Field(description="维修建议")
