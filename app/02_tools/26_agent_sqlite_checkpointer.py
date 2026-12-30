"""
    SQLite
"""
import sqlite3
from pathlib import Path

from langchain_core.messages import ToolMessage, HumanMessage

from app.config.llm import get_model
from langchain.tools import ToolRuntime, tool
from langchain_core.tools import tool
from langchain.agents import create_agent, AgentState
from langgraph.types import Command
from langgraph.checkpoint.sqlite import SqliteSaver

# MODE = "write"：第一次运行，查询并保存温度
# MODE = "read"：关闭程序后重新运行，恢复之前的温度
MODE = "write"

# 数据库文件固定放在项目根目录
BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "device_checkpoints.sqlite"

# 自定义 Agent 状态
class DeviceAgentState(AgentState):
    device_id: str
    temperature: int | None
    risk_level: str

@tool
def get_bearing_temperature(runtime:ToolRuntime) -> Command:
    """查询当前设备的轴承温度，并将查询结果保存到 Agent State。"""
    device_id = runtime.state["device_id"]
    if not device_id:
        return Command(update={
            "messages":[
                ToolMessage(content="缺少设备编号，无法查询温度。", tool_call_id=runtime.tool_call_id)
            ]
        })
    temperature= 85
    risk_level = "high" if temperature>=80 else "normal"
    return Command(update={
        "temperature":temperature,
        "risk_level":risk_level,
        "messages":[
            ToolMessage(content=f"设备 {device_id} 的轴承温度为 {temperature}℃。", tool_call_id=runtime.tool_call_id)
        ]
    })

def main() -> None:

    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    try:
        cp = SqliteSaver(conn)
        agent = create_agent(
            model=get_model(),
            system_prompt=(
                "你是设备运维助手。"
                "如果当前 State 中没有设备温度，必须调用温度查询工具。"
                "如果 State 中已经有温度，优先使用已有记录回答，"
                "不要重复调用工具。"
                "回答时准确说明设备编号和温度。"
            ),
            tools=[get_bearing_temperature],
            state_schema=DeviceAgentState,
            checkpointer=cp)
        config = {
            "configurable": {"thread_id": "device-session-001"}
        }
        if MODE == "write":
            # 第一次运行：提供设备编号，触发工具查询
            agent_input = {
                "messages": [HumanMessage(content="查询 M001 设备的轴承温度。")],
                "device_id": "M001"
            }
        elif MODE == "read":
            # 第二次运行：不提供设备编号和温度
            agent_input = {
                "messages": [
                    HumanMessage(content="M001 之前记录的轴承温度是多少？")
                ]
            }
        else:
            raise ValueError("MODE 只能是 write 或 read")

        result = agent.invoke(agent_input, config=config)

        # 打印 Agent 最终回答
        print("\nAgent 回答：")
        print(result["messages"][-1].content)
        # 从 Checkpointer 读取当前会话的最新状态
        snapshot = agent.get_state(config)

        print("\n当前持久化状态：")
        print("设备编号：", snapshot.values.get("device_id"))
        print("轴承温度：", snapshot.values.get("temperature"))
        print("风险等级：", snapshot.values.get("risk_level"))

        print("\n数据库路径：", DB_PATH)
    finally:
        conn.close()
    # 原这个方法会报错
    # with SqliteSaver.from_conn_string(str(DB_PATH)) as cp:
    #     agent = create_agent(
    #         model=get_model(),
    #         system_prompt=(
    #             "你是设备运维助手。"
    #             "如果当前 State 中没有设备温度，必须调用温度查询工具。"
    #             "如果 State 中已经有温度，优先使用已有记录回答，"
    #             "不要重复调用工具。"
    #             "回答时准确说明设备编号和温度。"
    #         ),
    #         tools=[get_bearing_temperature],
    #         state_schema=DeviceAgentState,
    #         checkpointer=cp)


if __name__ == "__main__":
    main()