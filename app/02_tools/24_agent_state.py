"""
    Agent 自定义 state 与状态管理
    - 让 Agent 在执行过程中保存和共享自己的业务数据
    - 默认 State 包含 messages 等框架需要的字段
        - State 是 Agent 通过状态更新机制，将节点或工具返回的更新合并到当前 State 中
    - 主要涉及：
        - TypedDict:字义字典结构及字段类型
        - Annotated:给字段附件额外的元数据或处理规则
        - operator.add:可以作为列表字段的 reducer，让新数据追加到旧数据
    创建 Agent时参数有：state_schema:type[AgentState]],指定 Agent 的状态结构



"""
from typing import TypedDict
from langchain.agents import AgentState

class DeviceAgentState(AgentState):
    # 继承 AgentState 保留 Agent 默认的 State 字段，如：messages，再添加自己的业务字段
    device_id:str
    temperature:int | None
    risk_level:str
    tool_call_count:int