"""
    Human-in-the-loop（人工介入与审批）
    - 让 Agent 在执行重要操作之前暂停，等待人工审批，再决定是否继续
    实现：
    - Agent 判断需要停机
    - Agent 请求调用停机工具
    - 系统暂停执行，等待人工审批
    - 人工批准后，执行停机工具
    - 人工拒绝后，不执行停机工具
    ** 让 Agent 保留自动分析能力，同时把关键操作的最终决定权交给人
    知识点
        interrupt()             在执行过程中暂停 Agent
        Command(resume=...)     恢复暂停的 Agent
        interrupt_before        在指定节点执行前暂停
        Checkpointer            保存暂停时的执行状态
        thread_id               找回对应的 Agent 执行现场
    核心API：HumanInTheLoopMiddleware里的两个关键点：
        - 负责在指定工具执行前暂停 Agent
        - interrupt_on 指定哪些工具需要人工审批
            - True 允许 approve、eidt、reject
            - {"allowed_decisions":["approve", "reject"]} 只允许批准或拒绝
            - {"allowed_decisions:['approve']"} 只允许批准


"""
import sqlite3
import uuid
from pathlib import Path

from langchain.agents.middleware import HumanInTheLoopMiddleware
from app.config.llm import get_model
from langchain.agents import create_agent
from langgraph.types import Command
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

# 4. 创建 Agent
DB_PATH = Path(__file__).resolve().parent / "device_approval.sqlite"
conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)


@tool
def shutdown_device(device_id:str) -> str:
    """执行设备停机操作，需要人工审批。"""
    print(f"\n[工具执行] 正在执行设备停机：{device_id}")
    # 本次仅模拟停机，不操作真实设备
    return f"设备 {device_id} 已成功停机（模拟操作）"

hitl = HumanInTheLoopMiddleware(interrupt_on={"shutdown_device":{"allowed_decisions":["approve", "edit", "reject"]}})
cp = SqliteSaver(conn)
cp.setup()
agent = create_agent(
    model=get_model(),
    tools=[shutdown_device],
    system_prompt=(
        "你是工业设备运维助手。"
        "当用户明确要求停机时，必须调用 shutdown_device 工具。"
        "不得声称设备已经停机，除非工具确实执行成功。"
    ),
    middleware=[hitl],
    checkpointer=cp
)

def main() -> None:
    _config = {"configurable":{"thread_id":f"device-M001-{uuid.uuid4().hex[:8]}"}}
    try:
        print("第一次调用 Agent")
        result = agent.invoke({"messages":[{"role":"user", "content":"请停掉 M001 设备。"}]}, config=_config)
        # 6. 检查是否发生人工中断
        interrupts = result.get("__interrupt__", [])
        if not interrupts:
            print("Agent 没有产生人工审批请求。")
            print(result["messages"][-1].content)
            return
        print("\n========== 等待人工审批 ==========")
        for interrupt in interrupts:
            print("中断信息：", interrupt.value)
        print("\n设备停机工具尚未执行。")
        decisiton = input("\n请输入审批结果（approve/reject）：").strip().lower()
        if decisiton == "approve":
            resume_data = {"decisions":[{"type":"approve"}]}
        elif decisiton == "edit":
            new_device_id=input('请输入修改后的设备编号：')
            resume_data={
                "decisions":[
                    {
                        "type":"edit",
                        "edited_action":{
                            "name":'shutdown_device',
                            "args":{
                                "device_id":new_device_id
                            }
                        }
                    }
                ]
            }
        elif decisiton == "reject":
            reason = input("请输入拒绝原因")
            resume_data={"decisions":[{"type":"reject", "message":reason}]}
        else:
            print("审批结果无效，本次不恢复 Agent")
            return
        print("\n ========== 恢复 Agent ==========")
        result = agent.invoke(Command(resume=resume_data), config=_config)
        print("\n========== 最终结果 ==========")
        for message in result['messages']:
            print(type(message).__name__, getattr(message, "content", ""))
    finally:
        conn.close()


if __name__ == "__main__":
    main()