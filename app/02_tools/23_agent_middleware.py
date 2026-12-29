"""
    Agent Middleware 完整机制
    - 允许我们在Agent执行生命周期的不同阶段插入自定义逻辑
        - 如：
            - 执行前检查用户权限
            - 调用模型前补充设备上下文
            - 模型生成后检查回答内容
            - 工具调用前检查参数
            - 工具执行后记录日志
            - Agent 结束后记录执行结果
    - 两类核心接口
        - 生命周期钩子（ Lifecycle Hooks ）- 在 Agent 特定阶段执行逻辑
            - before_agent          Agent 开始执行时， 只执行一次。     输入校验、初始化
            - before_model          每次调用模型之前执行               历史裁剪、上下文补充
            - after_model           每次模型响应之后执行               输出检查、工具调用检查
            - after_agent           Agent 执行结束时，只执行一次       保存结果，清理资源
            - 四个钩子都属于 langchain.agents.middleware，通过装饰器创建，也可以在 AgentMiddleware 子类中实现
            - 四个钩子在都有两个核心参数： get hook(state, runtime):
                - state:AgentState 当前 Agent 状态，包含消息历史等数据
                - runtime:Runtime  当前运行是上下文，提供运行环境信息
            - 四个钩子可以返回None或字典

        - 包装器（wrappers）- 包装一次完整的执行过程
            - wrap_model_tool(request, handler)模型调用
                - 用途：拦截模型请求，可以在模型调用前后执行逻辑，也可以修改请求、处理异常或重试
                - 返回值：ModelResponse，模型响应对象
            - wrap_tool_call(request, handler) 工具调用
                - 返回值：通常是ToolMessage，也可以是符合接口要求的控制结果
        - 组合关系：
            before_agent
                |
            before_model
                |
            wrap_model_call
                |
            模型执行
                |
            after_model
                |
                +------ 模型请求工具 ------+
                |                        |
                |                  wrap_tool_call
                |                       |
                |                    工具执行
                |                       |
                |                返回 ToolMessage
                |                      |
                +------ 再次调用模型 <-----+
                |
            模型不再请求工具
                |
            after_agent


"""
import logging
from langchain.agents import create_agent
from app.config.llm import get_model
from langchain.tools import tool
from langchain.agents.middleware import (
    before_agent,
    before_model,
    after_model,
    after_agent,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import ToolMessage
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
# 模拟设备数据
DEVICE_DATA = {
    "M001": 85,
    "M002": 72,
}
@tool
def get_bearing_temperature(device_id:str) -> int:
    """查询指定设备的轴承温度，返回摄氏度。"""
    logger.info("tool_查询设备温度：%s", device_id)
    if device_id not in DEVICE_DATA:
        raise ValueError(f"get_bearing_temperature设备不存在：{device_id}")
    return DEVICE_DATA[device_id]

# 1. Agent 启动前
@before_agent
def log_before_agent(state, runtime):
    logger.info("before_agent Agent 开始执行")
    logger.info("before_agent初始消息数量：%s", len(state["messages"]))

# 2. 每次模型调用前
@before_model
def log_before_model(state, runtime):
    logger.info("before_model模型调用前，消息数量：%s",len(state["messages"]))

# 3. 每次模型响应后
@after_model
def log_after_model(state, runtime):
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", [])
    logger.info("after_model模型响应完成")
    logger.info("after_model本次请求工具数量：%s", len(tool_calls))

# 4. Agent 执行结束后
@after_agent
def log_after_agent(state, runtime):
    logger.info("after_agent Agent 执行结束")
    logger.info("after_agent 最终消息数量：%s", len(state["messages"]))


# 5. 包装模型调用
@wrap_model_call
def monitor_model(request, handler):
    logger.info("wrap_model_call 进入模型调用包装器")
    response = handler(request)
    logger.info("wrap_model_call 离开模型调用包装器")
    return response


# 6. 包装工具调用
@wrap_tool_call
def handle_tool_error(request, handler):
    logger.info( "wrap_tool_call 准备执行工具：%s", request.tool_call["name"])
    try:
        result = handler(request)
        logger.info("工具执行成功")
        return result

    except Exception as e:
        logger.exception("工具执行失败")
        return ToolMessage(
            content=f"工具执行失败：{str(e)}",
            tool_call_id=request.tool_call["id"]
        )

agent = create_agent(
    model=get_model(),
    middleware=[
        log_before_agent,
        log_before_model,
        monitor_model,
        log_after_model,
        handle_tool_error,
        log_after_agent
    ],
    tools=[get_bearing_temperature],
    system_prompt=(
        "你是设备运维助手。"
        "根据工具查询结果回答，不得编造数据。"
    )
)

def main() -> None:
    agent_input = {
        "messages":[
            {"role":"user", "content":"查询 M001 的轴承温度。"}
        ]
    }
    result = agent.invoke(agent_input)
    print("\n最终回答：")
    print(result["messages"][-1].content)

if __name__ == "__main__":
    main()