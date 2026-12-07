from langchain_core.runnables import RunnableBranch, RunnableLambda


def format_result(result:dict) -> str:
    return f"答复：{result['answer']}"

def handler_order(text:str) -> dict:
    print('进入订单分支，收到：', text)
    return {"answer":"你的订单正在配送中"}


def handler_chat(text:str) -> dict:
    print("进入普通问答分支，收到：", text)
    return {"answer":"你好，有什么可以帮你？"}

def main():
    branch = RunnableBranch((lambda text: "订单" in text, RunnableLambda(handler_order)), RunnableLambda(handler_chat))
    chain = branch | RunnableLambda(format_result)
    print("第一次调用")
    print(chain.invoke("帮我查询订单"))

    print("\n第二次调用")
    print(chain.invoke("你好"))


if __name__ == "__main__":
    main()