"""
    Agent 自定义 state 与状态管理
    - 让 Agent 在执行过程中保存和共享自己的业务数据
    - 默认 State 包含 messages 等框架需要的字段
        - State 是 Agent 通过状态更新机制，将节点或工具返回的更新合并到当前 State 中
            - 字段更新规则：
                - 普通字段：新值覆盖旧值
                - 带 reducer 的字段：按照 reducer 定义合并新旧值
                - messages: Agent 已经为它配置消息追加机制，不应把它当普通字符串或普通列表覆盖。
    - 主要涉及：
        - TypedDict:字义字典结构及字段类型
        - Annotated:给字段附件额外的元数据或处理规则
        - operator.add:可以作为列表字段的 reducer，让新数据追加到旧数据
    创建 Agent时参数有：state_schema:type[AgentState],指定 Agent 的状态结构
        - 用于为 Agent 扩展自定义状态字段，让 Agent 在运行过程中携带超出默认消息列表的额外数据。

    ** 自定义字段必须符合对应的类型定义。state_schema 是结构定义，不代表状态会自动跨多次调用持久化。

    - 读取
        Langchain 提供 ToolRuntime，让工具访问当前 Agent 的运行状态
            - runtime.sate              读取当前 Agent State
            - runtime.context           读取本次运行的上下文
            - runtime.tool_call_id      读取当前工具调用ID
        ToolRuntime 是框架流入的参数，不会暴露给模型作为工具输入参数
    - 更新
        - Command
            - 不只是返回数据，而是告诉工作流：接下来应该修改什么状态，以及下一步应该执行哪个节点。
                - 更新State：把当前节点处理的结果写入工作流状态。
                - 控制流程：决定接下来跳转到哪个节点，崦不是始终按照固定边执行。
        - 可以返回 Command(update=...)，表示向 Agent 提交状态更新 其中：
            - update            字段，包含需要更新的State字段
                - ToolMessage   用于把工具执行结果关联回当前工具调用
            - goto              指定下一个节点，控制流程
            - graph             指定目标图，控制图的作用范围
            - resume            恢复中断的执行，接收人工反馈后继续


"""
import logging
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_model
from langchain_core.messages import ToolMessage

from app.config.llm import get_model
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 模拟设备数据
DEVICE_DATA = {
    "M001": 85,
    "M002": 72,
}

class DeviceAgentState(AgentState):
    # 继承 AgentState 保留 Agent 默认的 State 字段，如：messages，再添加自己的业务字段
    device_id:str
    temperature:int | None
    risk_level:str
    tool_call_count:int

@before_model
def monitor_state(state, runtime):
    logger.info("当前设备：%s", state["device_id"])
    logger.info("当前温度：%s", state["temperature"])
    logger.info("工具调用次数：%s", state["tool_call_count"])
    return None
@tool
def get_bearing_temperature(runtime:ToolRuntime) -> Command:
    """查询当前 Agent 状态中指定设备的轴承温度。"""
    device_id = runtime.state['device_id']
    logger.info("查询设备：%s", device_id)

    if device_id not in DEVICE_DATA:
        temperature = None
        risk_level = "unknown"
        result_text = f"设备不存在：{device_id}"
    else:
        temperature = DEVICE_DATA[device_id]
        if temperature >= 80:
            risk_level = "high"
        else:
            risk_level = "normal"
        result_text=f"设备 {device_id} 的轴承温度为 {temperature}℃"
    # 读取当前工具调用次数并加一
    tool_call_count = runtime.state["tool_call_count"] + 1
    logger.info("查询结果：%s", result_text)
    return Command(update={
        "temperature":temperature,
        "risk_level":risk_level,
        "tool_call_count":tool_call_count,
        # 必须把工具结果关联到当前工具调用
        "messages":[
            ToolMessage(content=result_text, tool_call_id=runtime.tool_call_id),
        ]
    })

agent = create_agent(
    model=get_model(),
    system_prompt=(
        "你是设备运维助手。"
        "用户要求查询设备温度时，调用查询工具。"
        "根据工具返回结果回答，不得编造数据。"
        "温度达到或超过80℃时，提示温度偏高。"
    ),
    tools=[get_bearing_temperature],
    middleware=[monitor_state],
    state_schema=DeviceAgentState
)

def main() -> None:
    agent_input = {
        "messages":"查询当前设备的轴承温度，并分析风险。",
        "device_id":"M001",
        "temperature":None,
        "risk_level":"unknown",
        "tool_call_count":0
    }
    result = agent.invoke(agent_input)

    print("\n最终回答：")
    print(result['messages'][-1].content)

    print("\n最终 Agent State：")
    print("设备编号：", result["device_id"])
    print("轴承温度：", result["temperature"])
    print("风险等级：", result["risk_level"])
    print("工具调用次数：", result["tool_call_count"])


if __name__ == "__main__":
    main()