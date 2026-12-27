"""
    create_agent
    - 参数：
        - recursion_limit
            - 通过调用时的配置限制Agent图执行的递归深度，避免 Agent 无限循环

"""
import os
import logging
from dotenv import load_dotenv

from app.core import config

load_dotenv()

from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain_core.tools import tool
from langchain_core.messages import AIMessage,ToolMessage

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("not DEEP")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

tools=[]
model = ChatDeepSeek(
    model="deepseek-flash",
    temperature=0.3,
    extra_body={"thinking": {"type": "disabled"}}
)
# ==========================================
# 4. 创建 Agent
# ==========================================
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="你是一个工业设备助手，可以使用工具查询设备温度和运行状态。",
    config={"recurtion":10}
)
# 不等于最多调用模型10次，也不等于最多执行工具10次，它限制的是图执行的递归深度
result = agent.invoke([{"role":"user", "content":""}], config={"recurtion":10})


