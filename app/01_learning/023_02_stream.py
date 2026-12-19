"""
    Callback 回调机制 （注册事件处理器，监听模型执行过程中的事件
    BaseCallbackHandler
    所属模块：langchain_core.callbacks
    用途：回调处理器的基础类。可以继承它，重写需要监听的事件方法
    方法：
    - on_llm_start() LLM开始运行
    - on_llm_new_token() LLM产生新的 Token
        - 模型流式生成新内容时触发。
        - 参数：
            - token：当前生成的文本片段
            - chunk：当前生成的消息块或文本块，可能为 None
            - run_id：本次运行 ID
            - parent_run_id：父级运行 ID
            - tags：运行标签
            - **kwargs：其他扩展参数

    - on_llm_end() LLM正常结束
        - 模型正常结束时触发
        - 参数
            - response：模型的运行结果，通常是 LLMResult。
            - run_id：本次运行的唯一 ID，
            - parent_run_id：父级运行 ID
            - tags：本次运行的标签

    - on_llm_error() LLM发生错误
        - 模型运行发生错误时触发。
        - 参数
            - error：异常对象。
            - run_id：本次运行的唯一 ID
            - parent_run_id：父级运行 ID
            - tags：本次运行的标签
    - on_chat_model_start() Chat Model 开始运行
        - 聊天模型开始运行时触发。
        - 参数：
            - serialized：模型的序列化信息
            - messages：输入的消息列表
            - run_id：本次运行的唯一 ID
            - parent_run_id：父级运行 ID
            - tags：本次运行的标签
            - metadata：附加元数据
            - **kwargs：其他扩展参数
    * LLM：传统文本补全模型接口
    * Chat Model：以消息形式输入和输出的聊天模型
    重点关注 on_chat_model_start() 以及流式生成相关事件

    gettattr(obj, name[,default]) 通过属性名（字符串）获取对象的属性值

"""
import inspect
from dotenv import load_dotenv
load_dotenv()
from langchain_deepseek import ChatDeepSeek
from langchain_core.callbacks import BaseCallbackHandler

# methods = [
#     "on_chat_model_start",
#     "on_llm_new_token",
#     "on_llm_end",
#     "on_llm_error",
# ]
#
# for method_name in methods:
#     method = getattr(BaseCallbackHandler, method_name)
#     print(f"\n方法：{method_name}")
#     print("签名：", inspect.signature(method))
#     print("说明：", inspect.getdoc(method))

# streaming=True, 用来控制模型是否启用流式生成 （控制模型是否启用流式生成）
model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, streaming=True, extra_body={"thinking":{"type":"disabled"}})
class MyCallbackHandler(BaseCallbackHandler):
    def on_chat_model_start(self, serialized, messages, **kwargs):
        print("\n模型开始运行")
    def on_llm_new_token(self, token, **kwargs):
        print('token:', token, end="", flush=True)
    def on_llm_end(self, response, **kwargs):
        print("\n模型结束")
    def on_llm_error(self, error, **kwargs):
        print(f'\n模型运行错误 {error}', end="", flush=True)

callback = MyCallbackHandler()

response = model.invoke("请用100字介绍工业设备轴承的作用。", config={"callbacks":[callback]}) #

print("\n\n最终回答：")
print(response.content)

