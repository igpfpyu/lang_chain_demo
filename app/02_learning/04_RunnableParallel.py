"""
    RunnableParallel 并行执行两条链
    把同一个输入交给多个分支，并按分支名称收集输出

"""
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_core.runnables import RunnableParallel
from langchain_core.output_parsers import StrOutputParser

model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{"type":"disabled"}})
def main() -> None:
    if not os.getenv("DEEPSEEK_API_KEY"):
        raise SystemExit("缺少 DEEPSEEK_API_KEY，请检查项目根目录的 .env。")

    definition_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端导师，用一句中文解释术语。"),
        ("human", "请解释 {term}。"),
    ])
    example_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是前端导师，给出一个具体的前端使用场景。"),
        ("human", "请给出一个涉及 {term} 的例子。"),
    ])
    parallel_chain = RunnableParallel(
        definition=definition_prompt | model | StrOutputParser(),
        example=example_prompt | model | StrOutputParser()
    )
    result = parallel_chain.invoke({"term":"CORS"})
    print("结果字段", list(result))
    print("定义", result['definition'])
    print("前端例子", result['example'])

if __name__ == '__main__':
    main()