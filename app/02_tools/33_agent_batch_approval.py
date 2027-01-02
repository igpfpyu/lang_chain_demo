"""
    多个工具同时需要人工审批
    HumanInTheLoopMiddleware的参数：interrupt_mode="batched"
        - 同一轮模型调用中，如果有多个工具需要审批，先收集这些调用，再一次暂停，等待人工提交一组决定
        - 规则：decisions的顺序必须与中断请求中的 action_requests顺序一致，不能假设工具定义顺序就是模型请求顺序
"""
import sqlite3
from pathlib import Path
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.tools import tool
from langchain.agents.middleware import HumanInTheLoopMiddleware
from app.config.llm import get_model
from langgraph.types import Command

@tool
def shutdown_device(device_id:str) -> str:
    """停止指定设备的运行"""
    print(f"[工具执行] 正在停止设备：{device_id}")
    return f"设备 {device_id} 已成功停机（模拟操作）"
@tool
def set_maintenance_mode(device_id:str, enabled:bool) -> str:
    """设置指定设备是否进入维护模式。"""
    print(
        f"[工具执行] 设置设备 {device_id} 维护模式：{enabled}"
    )
    return f"设备 {device_id} 维护模式已设置为：{enabled}（模拟操作）"


def main() -> None:
    db_path = Path(__file__).resolve().parent / "device_batch_approval.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)

    hitl = HumanInTheLoopMiddleware(
        interrupt_on={
            "shutdown_device": {
                "allowed_decisions": ["approve", "reject"]
            },
            "set_maintenance_mode": {
                "allowed_decisions": ["approve", "reject"]
            }
        },
        interrupt_mode="batched"
    )

    try:
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()
        agent = create_agent(
            model=get_model(),
            tools=[shutdown_device, set_maintenance_mode],
            system_prompt=(
                "你是设备运维助手。"
                "当用户要求设备停机并进入维护模式时，"
                "必须在同一轮模型调用中同时请求："
                "shutdown_device 和 set_maintenance_mode。"
                "不要只调用其中一个工具。"
                "根据工具执行结果如实回答。"
            ),
            middleware=[hitl],
            checkpointer=checkpointer
        )

        config = {"configurable":{"thread_id":"device-batch-M001"}}
        # 第一次调用：请求两个操作
        print("\n========== 第一次调用 ==========")
        result = agent.invoke({"messages":[{"role":"user", "content":"请停止 M001 设备，并将它切换为维护模式。"}]}, config=config)

        interrupts = result.get("__interrupt__", [])

        if not interrupts:
            print('没有触发人工审批')
            print(result['messages'][-1].content)
            return

        interrupt = interrupts[0]
        interrupt_value = interrupt.value
        action_requests = interrupt_value['action_requests']

        print("\n========== 待审批工具调用 ==========")

        for index, action in enumerate(action_requests, start=1):
            print(f"\n第 {index} 个工具调用：")
            print("工具名称：", action["name"])
            print("工具参数：", action["args"])

        decisions = []

        for action in action_requests:
            if action['name'] == "shutdown_device":
                decisions.append({"type":"approve"})
            elif action['name'] == "set_maintenance_mode":
                decisions.append({"type":"reject", "message":"暂不允许切换维护模式"})
            else:
                raise ValueError(f"未知工具调用：{action['name']}")
        print("\n========== 提交审批决定 ==========")
        print(decisions)
        result = agent.invoke(Command(resume={"decisions":decisions}), config=config)
        print("\n========== 最终结果 ==========")
        for message in result['messages']:
            print(f"\n 消息类型：{type(message).__name__}")
            print(message.content)

    finally:
        conn.close()


if __name__ == "__main__":
    main()