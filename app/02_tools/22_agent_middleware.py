import os
import logging
from dotenv import load_dotenv
from langchain_core.messages import ToolMessage

load_dotenv()

from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain.agents.middleware import wrap_tool_call
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
DEVICE_DATA = {
    "M001": 85,
    "M002": 72,
}
class MonitorCallback(BaseCallbackHandler):
    def on_chat_model_start(self, serialized, messages, **kwargs):
        logger.info("模型开始运行")
    def on_llm_end(self, response, **kwargs):
        logger.info("模型运行结束")

monitor_callback= MonitorCallback()
@tool
def get_bearing_temperature(device_id:str) -> int:
    """查询指定设备的轴承温度，返回摄氏度。"""
    logger.info("查询设备温度：%s", device_id)
    if device_id not in DEVICE_DATA:
        raise ValueError(f"设备不存在：{device_id}")
    return DEVICE_DATA[device_id]

@wrap_tool_call
def handle_tool_error(request, handler):
    try:
        return handler(request)
    except Exception as e:
        logger.error("工具执行失败")
        return ToolMessage(content=f"工具执行失败：{str(e)}", tool_call_id=request.tool_call['id'])


model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
agent = create_agent(
    model=model,
    system_prompt=(
        "你是设备运维助手。"
        "根据工具返回的信息回答。"
        "如果工具返回错误，向用户说明查询失败，不得编造数据。"
    ),
    tools=[get_bearing_temperature],
    middleware=[handle_tool_error]
)
def main() -> None:
    agent_input = {
        "messages": [
            {"role": "user", "content": "查询 M003 设备的轴承温度。"}
        ]
    }
    config = {
        "recursion_limit": 15,
        "tags": ["device_query"],
        "metadata": {"device_id": "M001"},
        "callbacks": [monitor_callback],
        "run_name": "device_analysis"
    }
    try:
        result = agent.invoke(agent_input, config=config)
        print("\n 最终回答")
        print(result["messages"][-1].content)
        print("\n 执行消息：")
        for message in result['messages']:
            print(type(message).__name__, message.content)
    except Exception as e:
        logger.exception(f"Agent 执行失败 {e}")


if __name__ == "__main__":
    main()