""" 限制历史消息数量 """
from langchain_core.messages import HumanMessage, AIMessage

def limit_history(data:dict) -> dict:
    history = data["history"]
    recent_history = history[-6:]
    return {**data, "history":recent_history}

history = [
    HumanMessage(content="问题1"),
    AIMessage(content="回答1"),
    HumanMessage(content="问题2"),
    AIMessage(content="回答2"),
    HumanMessage(content="问题3"),
    AIMessage(content="回答3"),
    HumanMessage(content="问题4"),
    AIMessage(content="回答4"),
]
result =limit_history({
    "history":history,
    "question":"问题五"
})

print("原始历史数量：", len(history))
print("传递给模型的历史数量：", len(result['history']))

for message in result['history']:
    print(message.type, message.content)