import os
import sqlite3
from contextlib import asynccontextmanager
from fastapi import FastAPI, APIRouter, HTTPException, Request

# LangChain 的聊天模型封装。ChatOpenAI 同时兼容 OpenAI 以及任何
# 暴露 OpenAI 格式接口的服务（DeepSeek、通义、Ollama 等）
from langchain_openai import ChatOpenAI

# ChatPromptTemplate 用来定义“提示词模板”，把用户输入和系统指令拼在一起
from langchain_core.prompts import ChatPromptTemplate

# StrOutputParser 把模型返回的 AIMessage 对象转成纯字符串，
# 这样前端拿到的就是干净的文字
from langchain_core.output_parsers import StrOutputParser

from langgraph.graph import StateGraph, MessagesState
from fastapi.responses import StreamingResponse
from src.chat.models import ChatRequest

from langchain.agents import create_agent
from langchain_core.tools import tool
from dotenv import load_dotenv
# from langgraph.checkpoint.memory import MemorySaver

# SqliteSaver不支持异步
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from langchain_core.messages import trim_messages


load_dotenv()


@tool
def get_weather(city:str) -> str:
    """ 获取指定城市的天气，city是城市名称 """
    return f"{city} 的天气：晴，25°C"

chat_router = APIRouter(prefix="/api/v1", tags=["chat"])

model = ChatOpenAI(
    model="deepseek-flash",  # DeepSeek 的当前模型名
    api_key=os.getenv("DEEPSEEK_API_KEY"),  # 从 .env 读取 DeepSeek 的 Key
    base_url="https://api.deepseek.com/v1",  # 指向 DeepSeek 的 API 地址
    temperature=0.3,
)

prompt = ChatPromptTemplate([
    ("system", "你是一个乐于助人的助手，请用简洁的中文回答问题。"),
    ("human", "{question}")
])
parser = StrOutputParser()
# checkpointer = MemorySaver()

chain = prompt | model | parser


def estimate_tokens(messages):
    return int(sum(len(m.content) for m in messages) * 0.6)

async def call_model(state:MessagesState):
    """
        这个函数就是一个“节点”：接收当前完整的 messages 列表，
        调用模型生成回复，返回新的消息追加到状态中。
        注意：这里用的是同步 invoke 的异步版本 ainvoke，
        因为 FastAPI 接口是 async 的，不能阻塞事件循环。
    """
    # state['messages'] 是当前会话的全部历史消息
    # 交给模型，模型根据完整上下文生成回复
    # response = await model.ainvoke(state['messages'])
    # 升级版
    # 只保留最近 N 条，或者按 token 预算裁剪
    trimmed = trim_messages(
        state["messages"],
        max_tokens=2000,    # 按 token 预算控制
        strategy="last",    # 保留最新的
        token_counter=estimate_tokens,  # 用你的模型来计数（用模型计数时会报错）
        include_system=True # 系统消息通常要保留
    )
    response = await model.ainvoke(trimmed)
    return {"messages": [response]}
# 3) 构建图：一个节点 + 编译时挂上 checkpointer
@asynccontextmanager
async def lifespan(app:FastAPI):
    async with AsyncSqliteSaver.from_conn_string("chat.db") as saver:

    # conn = sqlite3.connect("chat.db", check_same_thread=False)
        builder = StateGraph(MessagesState)
        builder.add_node("model", call_model) # 节点名叫 "model"
        builder.add_edge("__start__", "model")# 入口直接到 model
        builder.add_edge("model", "__end__") # model 执行完结束
    # graph = builder.compile(checkpointer = checkpointer) # ← 关键：挂上记忆
        await saver.setup()
        app.state.graph = builder.compile(checkpointer=saver)
        yield

agent = create_agent(model, tools=[get_weather], system_prompt="你是一个助手，需要天气信息时调用工具")

@chat_router.post("/chat", summary="chat")
async def chat(request: ChatRequest, req:Request, thread_id:str = "default"):
    """
        普通问答接口，客户端发一个问题，服务端等模型全部生成完毕后一次书生返回
        适用场景：短问题、不需要实时看到逐字输入的场景。
        新增 thread_id 查询参数（默认值方便测试）。
        前端传入同一个 thread_id，就是同一个对话。
    """
    if not thread_id:
        raise HTTPException(status_code=400, detail="thread_id 不能为空")
    # config 告诉 checkpointer：这次请求属于哪个 thread
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # 注意输入格式变了：graph 期望 {"messages": [...]}，
        # 不再是我们之前 chain 用的 {"question": "..."}
        graph = req.app.state.graph
        result = await graph.ainvoke({"messages":[("human", request.question)]}, config=config)  # ← 传入 thread_id，checkpointer 会自动读写历史
        # result = await agent.ainvoke({"messages": [("human",request.question)]}, config=config)
        answer = result["messages"][-1].content
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"模型调用失败：{e}")




@chat_router.post("/caht/stream")
async def chat_stream(request: ChatRequest):
    """
        流式问答接口：模型每生成一个token就立刻推给前端，
        用户体验是“逐字出现”，而不是等好几秒。
        核心是chain.astream():它返回一个异步迭代器，逐个产出文本片段。
    :param request:
    :return:
    """
    async def event_generator():
        """
            这个异步生成器负责把 LangChain 的输出转成 SSE 模式
            SSE：（server-Sent Events）的格式要求每条消息以“data：”开头，以两个换行符结束
        :return:
        """
        try:
            async for chunk in chain.astream({"question": request.question}):
                if chunk:
                    yield f"data:{chunk}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data:[ERROR] {e} \n\n"
    return StreamingResponse(event_generator(), media_type="text/event-stream")
