"""
    Callback 实际应用


"""
import inspect
import time
from dotenv import load_dotenv
load_dotenv()

from langchain_core.callbacks import BaseCallbackHandler
from langchain_deepseek import ChatDeepSeek
class MonitorCallback(BaseCallbackHandler):
    def __init__(self):
        self.start_times = {}
    # 模型开始运行时记录起始时间。
    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        # 使用 run_id 作为字典键，保存对应请求的开始时间
        self.start_times[run_id] = time.perf_counter() # 获取高精度计时器的当前值
        print("模型开始运行")

    def on_llm_end(self, response, *, run_id, **kwargs):
        # 根据 run_id 获取对应请求的开始时间
        start_time = self.start_times.pop(run_id, None)
        if start_time is None:
            print(f"\n[监控] 未找到开始时间，run_id={run_id}")
            return
        elapsed = time.perf_counter() - start_time # self.start_time
        print(
            f"\n[监控] 模型运行结束，"
            f"run_id={run_id}，耗时：{elapsed:.2f} 秒"
        )

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.start_times.pop(run_id, None)
        print(f"\n模型运行失败：{error}")


model = ChatDeepSeek(model="deepseek-flash", temperature=0.3, extra_body={"thinking":{'type':'disabled'}})

callback = MonitorCallback()
response = model.invoke("请简要介绍工业设备轴承的作用。", config={"callbacks":[callback]})
print('\n模型回答：')
print(response.content)

# print("on_chat_model_start：")
# print(inspect.signature(BaseCallbackHandler.on_chat_model_start))
#
# print("\non_llm_end：")
# print(inspect.signature(BaseCallbackHandler.on_llm_end))