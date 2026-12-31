"""
    Store - 跨 Thread 长期记忆
    - 不是 Thread 之间，如何共享和读取长期保存的数据
    store.setup()   初始化数据库表结构
    store.put(namespace=("factory", "devices"), key="M001", value={"workshop":"一号车间"})
        保存或更新一条数据
        @params nanmespace:tuple[str, ...] 数据所属命名空间
        @params key：str 数据惟一标识
        @params value:Mapping[str, any] 实际保存的数据
        @params index:False | str | list | None 控制语义索引
        @params ttl:float | None  数据有效时间，单位分钟，取决于后端支持
        * 同一个 Namespace 下，使用相同的 Key 再次put()，会更新对应数据，而不是新增一条同 Key 记录
    store.get(("factory", "devices"), "M001")
        - 根据 Namespace 和 Key 精确读取一条数据
        - 读取实际业务数据：item.value
        其他属性：
            - item.key
            - item.namespace
            - item.created_at 创建时间
            - item.updated_at 更新时间
    store.search(("factory", "devices"), limit=10) 搜索指定 Namespace 前缀下的数据。返回 Item 列表
        参数：
            - namespace_perfix:tuple[str, ...]  搜索的命名空间前缀
            - query:str         语义搜索内容，需要索引支持
            - filter:dict       根据数据字段过滤
            - limit:int         最大返回的数量
            - offset:int        路过前面的结果数量
    store.delete(("factory", "devices"), "M001")  删除指定数据
        参数：namespace, key

    执行机制分析：Store 如何进入 Agent
        Store 通过 create_agent() 的 store 参数流入，然后工具通过 runtime.store 访问



"""

from app.config.llm import get_model
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import InMemorySaver

store = InMemoryStore()
# checkpointer = InMemorySaver()

@tool
def save_device_location(device_id:str, workshop:str, runtime:ToolRuntime):
    """保存设备的安装车间信息到长期记忆。"""
    memory_store = runtime.store
    if memory_store is None:
        return "长期记忆 Store 不可用"
    memory_store.put(("factory", "devices"), device_id, {"workshop": workshop})
    return f"已保存设备 {device_id} 的安装位置：{workshop}"

@tool
def get_device_location(device_id:str, runtime:ToolRuntime) -> str:
    """从长期记忆中查询设备的安装车间。"""
    memory_store = runtime.store
    if memory_store is None:
        return "长期记忆 Store 不可用。"
    item = memory_store.get(("factory", "devices"), device_id)
    if item is None:
        return f"没有找到设备 {device_id} 的安装记录"
    workshop = item.value['workshop']
    return f"设备 {device_id} 安装在：{workshop}"


agent = create_agent(
    model=get_model(),
    tools=[
        save_device_location,
        get_device_location,
    ],
    system_prompt=(
        "你是设备运维助手。"
        "用户要求保存设备安装位置时，必须调用保存工具。"
        "用户询问设备安装位置时，必须调用查询工具。"
        "不能编造设备信息。"
    ),
    store=store,
    # checkpointer=checkpointer
)
def main() -> None:
    # Thread A：保存设备信息
    print("\n========== Thread A：保存信息 ==========")
    inp = {
        "messages":[
            {"role":"user", "content":"记录一下：M001 设备安装在一号车间。"}
        ]
    }
    result_a = agent.invoke(inp, config={"configurable":{"thread_id":"thread-A"}})

    print(result_a["messages"][-1].content)

    print("\n========== Thread A：保存信息 ==========")
    result_b = agent.invoke({"messages":[{"role":"user","content":"M001 设备安装在哪个车间？"}]}, config={"configurable":{"thread_id":"thread-B"}})
    print(result_b["messages"][-1].content)

    # 直接检查 Store 中的数据
    print("\n========== Store 数据 ==========")

    item = store.get(("factory", "devices"), "M001")
    print(item.value if item else None)


if __name__ == "__main__":
    main()

