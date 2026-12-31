"""
    SqliteStore
    持久化长期记忆
    namespace
        - 标识来自可信的身份认证上下文，不能直接相信模型传入的用户ID，Namespace 是数据组织方式，不自动代替权限校验
"""
from pathlib import Path
from app.config.llm import get_model
from langchain.agents import create_agent
from langgraph.store.sqlite import SqliteStore
from langchain_core.tools import tool
from langchain.tools import ToolRuntime

# write：保存设备信息
# read：重新运行程序，读取之前保存的信息
MODE = "read"

# 数据库放在项目根目录
BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "device_memory.sqlite"

@tool
def save_device_location(device_id:str, workshop:str, runtime:ToolRuntime):
    """保存设备安装车间信息到长期记忆。"""
    store = runtime.store
    store.put(("factory", "device"), device_id, {"workshop":workshop})
    return f"已保存 {device_id} 的安装位置: {workshop}"

@tool
def get_device_location(device_id:str, runtime:ToolRuntime):
    """从长期记忆中查询设备安装车间。"""
    store = runtime.store
    item = store.get(("factory", "device"), device_id)
    if item is None:
        return f"没有找到设备 {device_id} 的安装记录"
    return f"{device_id} 安装在：{item.value['workshop']}"

def main() -> None:
    with SqliteStore.from_conn_string(str(DB_PATH)) as store:
        store.setup()

        agent = create_agent(
            model=get_model(),
            tools=[ save_device_location, get_device_location],
            system_prompt=(
                "你是设备运维助手。"
                "用户要求保存设备安装位置时，必须调用保存工具。"
                "用户询问设备安装位置时，必须调用查询工具。"
                "不能编造设备信息。"
            ),
            store=store
        )
        if MODE == "write":
            config = {
                "configurable":{"thread_id":"thread-A"}
            }
            question = "记录一下：M001 设备安装在一号车间。"
        elif MODE == "read":
            # Thread B：读取信息
            config = {
                "configurable": {
                    "thread_id": "thread-B",
                }
            }
            question = "M001 设备安装在哪个车间？"
        else:
            raise ValueError("MODE 只能是 Write 或 Read")

        result = agent.invoke({"messages":[{"role":"user", "content":question}]}, config=config)
        print("\nAgent 回答：")
        print(result["messages"][-1].content)

        item = store.get(("factory", "devices"), "M001")
        print("\nSQLite Store 数据：")
        print(item.value if item else None)
        print("\n数据库路径：", DB_PATH)



if __name__ == "__main__":
    main()