"""
    Agent 运行配置与执行控制
    - 避免 Agent 无限循环、执行过多步骤，以及如何传递运行配置
        - config:RunnableConfig            Agent 运行配置
        - recursion_limit:int              限制图执行的递归深度
        - max_steps                        等执行限制的实现思路
    @wrap_tool_call 工具调用中间件装饰器
    - 将普通函数包装工具调用中间件，让我们能够在工具执行前后增加控制逻辑


"""
import os
import logging
from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain_core.callbacks import BaseCallbackHandler
from langchain.agents.middleware import wrap_tool_call
from langchain.tools import tool
from langchain.messages import ToolMessage


if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

logger = logging.getLogger(__name__)

# 工具调用次数限制
MAX_TOOL_CALLS = 3
tool_call_count = 0
class MonitorCallback(BaseCallbackHandler):
    def on_chat_model_start(self, serialized, messages, **kwargs):
        logger.info("模型开始运行")
    def on_llm_end(self, response, **kwargs):
        logger.info("模型运行结束")

monitor_callback = MonitorCallback()
@tool
def get_bearing_temperature(device_id:str) -> int:
    """查询指定设备的轴承温度，返回摄氏度。"""
    temperatures = {
        "M001":85,
        "M002":90
    }
    if device_id not in temperatures:
        raise ValueError(f"设备不存在：{device_id}")
    logger.info("查询轴承温度：%s", device_id)
    return temperatures[device_id]
@tool
def get_device_status(device_id:str) -> str:
    """查询指定设备的运行状态，不查询温度。"""
    status={
        "M001":"运行正常",
        "M002":"运行异常"
    }
    if device_id not in status:
        raise ValueError(f"设备不存在：{device_id}")
    logger.info("查询设备状态：%s", device_id)
    return status[device_id]

@wrap_tool_call # 将普通函数包装工具调用中间件，让我们能够在工具执行前后增加控制逻辑
def limit_tool_calls(request, handler):
    # request 包含当前工具调用请求信息，例如工具名称和调用参数
    # handler 负责继续执行当前工具调用处理器
    print('开始')
    global tool_call_count
    if tool_call_count >= MAX_TOOL_CALLS:
        logger.error("工具调用次数达到上限")
        return RuntimeError("工具调用次数已达到上限")
    tool_call_count += 1
    logger.info("工具调用次数：%s/%s", tool_call_count, MAX_TOOL_CALLS)
    try:
        return handler(request)
    except Exception as e:
        print(f"工具执行失败：{e}")
        # raise RuntimeError("工具执行失败")
        return ToolMessage(content=f"工具执行失败：{str(e)}", tool_call_id=request.tool_call['id'])
    finally:
        print('结束')


model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
prompt="你是设备运维助手。根据工具查询结果回答，不得编造数据。"
# middleware 中间件列表 表示 Agent 执行工具调用时经过这个中间件


agent = create_agent(model=model, tools=[get_bearing_temperature, get_device_status], system_prompt=prompt, middleware=[limit_tool_calls])

def main() -> None:
    global tool_call_count
    tool_call_count = 0
    agent_input ={
        "messages":[
            {"role":"user", "content":"查询 M001 的轴承温度和运行状态，并分析情况。"}
        ]
    }
    config = {
        "recursion_limit":15,
        "tags":["device_query"],
        "metadata":{"device_id":"M001"},
        "callbacks":[monitor_callback],
        "run_name":"device_analysis"
    }
    try:
        result = agent.invoke(agent_input, config=config)
        print(f"最终回答：{result["messages"][-1].content}")
    except RuntimeError as e:
        logger.exception(e)
    except Exception as e:
        logger.exception("Agent 发生未知异常")


if __name__ == "__main__":
    main()