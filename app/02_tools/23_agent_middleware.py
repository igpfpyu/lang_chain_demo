"""
    Agent Middleware 完整机制
    - 允许我们在Agent执行生命周期的不同阶段插入自定义逻辑
        - 如：
            - 执行前检查用户权限
            - 调用模型前补充设备上下文
            - 模型生成后检查回答内容
            - 工具调用前检查参数
            - 工具执行后记录日志
            - Agent 结束后记录执行结果
    - 两类核心接口
        - 生命周期钩子（ Lifecycle Hooks ）- 在 Agent 特定阶段执行逻辑
            - before_agent          Agent 开始执行时， 只执行一次。     输入校验、初始化
            - before_model          每次调用模型之前执行               历史裁剪、上下文补充
            - after_model           每次模型响应之后执行               输出检查、工具调用检查
            - after_agent           Agent 执行结束时，只执行一次       保存结果，清理资源
            - 四个钩子都属于 langchain.agents.middleware，通过装饰器创建，也可以在 AgentMiddleware 子类中实现
            - 四个钩子在都有两个核心参数： get hook(state, runtime):
                - state:AgentState 当前 Agent 状态，包含消息历史等数据
                - runtime:Runtime  当前运行是上下文，提供运行环境信息
            - 四个钩子可以返回None或字典

        - 包装器（wrappers）- 包装一次完整的执行过程
            - wrap_model_tool(request, handler)模型调用
                - 用途：拦截模型请求，可以在模型调用前后执行逻辑，也可以修改请求、处理异常或重试
                - 返回值：ModelResponse，模型响应对象
            - wrap_tool_call(request, handler) 工具调用
                - 返回值：通常是ToolMessage，也可以是符合接口要求的控制结果


"""