"""
    with_retry - 适合处理临时性错误，例如网络超时、服务暂时不可用。它会重新执行被包装的Runnable
        retry_chain = chain.with_retry(stop_after_attempt=3)
        解决【再试一次可能成功】

    with_fallbacks - 适合主链最终无法完成时，切换到备用Runnable
        safe_chain = chain.with_fallbacks([fallback_chain])
        解决【主路径已经不可用，换一条路径】
"""
import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_deepseek import ChatDeepSeek

if not os.getenv("DEEPSEEK_API_KEY"):
    raise SystemExit("DEEPSEEK_API_KEY not set")

def local_fallback(inputs:dict[str, str]) -> str:
    return f"暂时无法调用模型。你查询的术语是：{inputs['term']}"


def main() -> None:
    model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, timeout=15, max_retries=0, extra_body={"thrinking":{"type":"disabled"}})
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端导师。请用中文解释术语，并举一个前端场景。"),
        ("human", "请解释 {term}。"),
    ])
    base_chain = prompt | model |StrOutputParser()
    # 网络临时失败时，最多重新执行三次基础链。
    retry_chain=base_chain.with_retry(stop_after_attempt=3, retry_if_exception_type=(TimeoutError,))
    ## 备用链和主链接收相同的输入字典。
    fallbakc_chain = RunnableLambda(local_fallback)
    # 重试仍失败时，执行备用链。
    safe_chain = retry_chain.with_fallbacks([fallbakc_chain])

    result = safe_chain.invoke({"term":"CORS"})
    print(result)

if __name__ == "__main__":
    main()