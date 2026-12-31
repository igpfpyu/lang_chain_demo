"""
    store_search()
    持久化长期记忆
    namespace
        - 标识来自可信的身份认证上下文，不能直接相信模型传入的用户ID，Namespace 是数据组织方式，不自动代替权限校验
    store.get() 通过完整的 Namespace 和 Key 精确读取一条数据
    store.search() 通过 Namespace 前缀查找多条数据，可以附加过滤条件

    * list_namespaces() 查看 Namespace 结构
"""
from pathlib import Path
from langgraph.store.sqlite import SqliteStore
# 数据库放在项目根目录
BASE_DIR:str = str(Path(__file__).resolve().parents[2])
DB_PATH:str =f"{BASE_DIR}/device_memory.sqlite"
devices = [
    {
        "device_id": "M001",
        "workshop": "一号车间",
        "status": "running",
    },
    {
        "device_id": "M002",
        "workshop": "二号车间",
        "status": "stopped",
    },
    {
        "device_id": "M003",
        "workshop": "一号车间",
        "status": "running",
    },
]

def main() -> None:
    with SqliteStore.from_conn_string(DB_PATH) as store:
        store.setup()
        for device in devices:
            store.put(("factories", "F001", "devices"), device['device_id'], {"workshop":device['workshop'], "status":device['status']})
        store.put(("factories", "F002", "devices"), "M001", {"workshop": "三号车间", "status": "running"})
        # 1. 查询 F001 工厂的所有设备
        print("\n========== F001 所有设备 ==========")
        items = store.search(("factories", "F001", "devices"), limit=10)
        for item in items:
            print(item.key, item.value)
        # 2. 查询 F001 工厂正在运行的设备
        print("\n========== F001 运行中的设备 ==========")
        items = store.search(("factories", "F001", "devices"), filter={"status":"running"}, limit=10)
        for item in items:
            print(item.key, item.value)
        # 3. 查询 F001 工厂所有设备相关记录
        print("\n========== F001 设备数据 ==========")
        items = store.search(("factories", "F001"), limit=10)
        for item in items:
            print(item.namespace, item.key, item.value)

        # 4. 精确读取 F002 的 M001
        print("\n========== F002 的 M001 ==========")
        item = store.get(("factories", "F002", "devices"), "M001")
        print(item.value if item else None)
if __name__ == "__main__":
    main()