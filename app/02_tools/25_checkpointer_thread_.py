"""
    Checkpointer、Thread 与 Agent 状态持久化
    - Agent 执行后一次任务后，程序退出或再次调用 Agent、怎样让它继续使用之前保存的状态
    - Checkpointer      保存和恢复 Agent 执行状态
    - Thread            标识一条持续的 Agent 执行会话
    - Thread ID         标识具体会话，供Checkpointer查找状态
    - Checkpoinnter 负责保存，Thread ID 负责找到对应的状态
    from langgraph.checkpointer.memory import InMemorySaver
    - 创建一个内存型 Chaeckpointer，用于保存 Agent 的状态快照。
        -  cp = InMemorySaver(serde:SerializerProtocol | None, factory:type[defaultdict])
            - serde     自定义状态序列化方式
            - factory   内部存储容器工厂
    ** InMemorySaver 只保存在当前 Python 进程的内存中， 适合学习和测试，程序退出后，数据不会保留。生产环境应使用数据库型Chaeckpointer
"""
import logging
from app.config.llm import get_model
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_model
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool, ToolRuntime
from langgraph.types import Command
from langchain.messages import ToolMessage

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DeviceAgentState(AgentState):
    device_id: str
    temperature: int | None
    risk_level: str
    tool_call_count: int

# 模拟设备数据
DEVICE_DATA = {
    "M001": 85,
    "M002": 72,
}
@before_model
def monitor_state(state, runtime):
    logger.info("当前设备：%s", state.get("device_id"))
    logger.info("当前温度：%s", state.get("temperature"))
    logger.info("当前风险：%s", state.get("risk_level"))
    logger.info("工具调用次数：%s", state.get("tool_call_count"))

    return None

@tool
def get_bearing_temperature(runtime:ToolRuntime) -> Command:
    """查询当前 Agent State 中指定设备的轴承温度。"""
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
            risk_level = "noraml"
        result_text = (f"设置 {device_id}的l轴承温度为 { temperature }℃，", f"风险等级为 {risk_level}")
    tool_call_count = runtime.state['tool_call_count'] + 1
    return Command(update={
        "temperature":temperature,
        "risk_level":risk_level,
        "tool_call_count":tool_call_count,
        "messages":[
            ToolMessage(content=result_text, tool_call_id = runtime.tool_call_id )
        ]
    })


checkpointer = InMemorySaver()

agent = create_agent(
    model=get_model(),
    tools=[get_bearing_temperature],
    system_prompt=(
        "你是设备运维助手。"
        "用户明确要求查询新的设备温度时，调用查询工具。"
        "如果用户询问之前查询过的结果，"
        "直接根据历史消息回答，不要重复调用工具。"
        "根据真实查询结果回答，不得编造数据。"
    ),
    middleware=[monitor_state],
    state_schema=DeviceAgentState,
    checkpointer=checkpointer,
)

def main() -> None:
    agent_input={
        "messages":[
            {"role":"user", "content":"查询 M001 的轴承温度。"}
        ],
        "device_id": "M001",
        "temperature": None,
        "risk_level": "unknown",
        "tool_call_count": 0,
    }
    config ={
        "configurable":{
            "thread_id":"device-session-001"
        }
    }
    result = agent.invoke(agent_input, config=config)
    print("\n第一次最终回答：")
    print(result["messages"][-1].content)


    print("\n========== 第二次调用 ==========")
    second_result = agent.invoke({
            "messages": [
                {"role": "user", "content": "刚才查询的温度和风险等级是多少？"}
            ]
        }, config=config)
    print("\n第二次最终回答：")
    print(second_result["messages"][-1].content)

    # 再次查看 State
    second_snapshot = agent.get_state(config)
    # - snapshot.values：当前 State 数据。
    # - snapshot.config：当前检查点配置。
    # - snapshot.next：下一步待执行节点。
    # - snapshot.metadata：检查点元数据。

    print("\n第二次调用后的 State：")
    print(second_snapshot.values)

    print("\n最终状态检查：")
    print("设备编号：", second_snapshot.values["device_id"])
    print("温度：", second_snapshot.values["temperature"])
    print("风险等级：", second_snapshot.values["risk_level"])
    print("工具调用次数：", second_snapshot.values["tool_call_count"])


if __name__  == '__main__':
    main()