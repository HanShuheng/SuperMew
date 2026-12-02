"""Agent 层 —— 对话的"大脑"：决定要不要查知识库、生成最终回答；同时负责对话历史的存取。

【Agent 是什么】
    让 LLM 自主决定"要不要调用工具"的机制。流程：
        用户提问 → LLM 看到可用工具的说明 → 决定直接回答，还是先调用某个工具
                 → 工具返回结果 → LLM 结合结果生成回答
    本项目给 Agent 两个工具（定义在 tools.py）：
        get_current_weather    查天气（演示用）
        search_knowledge_base  查知识库（内部跑完整的 RAG 流水线 rag_pipeline.py）

【两种调用方式】
    chat_with_agent          同步：等全部跑完，一次性返回结果
    chat_with_agent_stream   流式：边生成边推送（前端实际用的是这个，SSE + 打字机效果）

【消息类型】（langchain_core.messages，相当于对话里的几种角色）
    SystemMessage    系统设定：告诉 LLM 它是谁、要遵守什么规则
    HumanMessage     用户说的话
    AIMessage        LLM 说的话
    AIMessageChunk   流式输出时，LLM 回复的一个小片段

【几个 Python 写法说明】
    async def / await       异步函数。await 表示"等这件事完成，等待期间把执行权让出去"
    async for               异步遍历：每等到一个结果就处理一个
    yield                   生成器：执行到 yield 就"吐出"一个值并暂停，下次从这里继续
    nonlocal x              内层函数要修改外层函数的变量时必须先声明
    asyncio.create_task     起一个后台任务（可以理解成"另开一个线程去跑"）
"""
from dotenv import load_dotenv
import os
import json
import asyncio
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, SystemMessage
from tools import get_current_weather, search_knowledge_base, get_last_rag_context, reset_tool_call_guards, set_rag_step_queue
from datetime import datetime

load_dotenv()

# LLM 配置（从 .env 读取）：Key、模型名、服务地址
API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")

class ConversationStorage:
    """对话存储 —— 把每个会话的消息存成本地 JSON 文件（默认 data/customer_service_history.json）。

    文件结构：
        {
          "<user_id>": {
            "<session_id>": {
                "messages": [ {"type": "human"/"ai"/"system", "content": "...", "timestamp": "...", "rag_trace": {...}}, ... ],
                "metadata": {},
                "updated_at": "2026-01-01T12:00:00"
              }
          }
        }
    相当于两张嵌套的 Map：Map<userId, Map<sessionId, Session>>。
    每次读写都是"整个文件读入 / 整个文件写回"。
    """

    def __init__(self, storage_file: str = None):
        if storage_file:
            # 指定了路径：转成绝对路径
            storage_path = os.path.abspath(storage_file)
        else:
            # 默认路径：<项目根>/data/customer_service_history.json
            package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            data_dir = os.path.join(package_root, "data")
            os.makedirs(data_dir, exist_ok=True)
            storage_path = os.path.join(data_dir, "customer_service_history.json")

        self.storage_file = storage_path

    def save(self, user_id: str, session_id: str, messages: list, metadata: dict = None, extra_message_data: list = None):
        """保存对话（用本次的 messages 整体覆盖该会话）。

        :param messages: 消息对象列表（HumanMessage / AIMessage / SystemMessage）
        :param extra_message_data: 与 messages 一一对应的附加数据列表，目前只有 AI 回复那条带 rag_trace
        """
        data = self._load()

        # 用户不存在就先建一层
        if user_id not in data:
            data[user_id] = {}

        # 把消息对象转成可存 JSON 的字典列表
        serialized = []
        # enumerate(messages)：遍历时带下标 idx
        for idx, msg in enumerate(messages):
            record = {
                "type": msg.type,                 # "human" / "ai" / "system"
                "content": msg.content,
                # 注意：这里记的是"保存时刻"，所以同一会话里所有消息的时间戳都相同
                "timestamp": datetime.now().isoformat()
            }
            # 这条消息有附加数据，且附加数据里带 rag_trace，就一起存下来
            if extra_message_data and idx < len(extra_message_data):
                extra = extra_message_data[idx] or {}
                if "rag_trace" in extra:
                    record["rag_trace"] = extra["rag_trace"]
            serialized.append(record)

        # 覆盖写入该会话
        data[user_id][session_id] = {
            "messages": serialized,
            "metadata": metadata or {},
            "updated_at": datetime.now().isoformat()
        }

        # with open(...) as f：相当于 Java 的 try-with-resources，自动关闭文件
        # ensure_ascii=False：中文原样保存；indent=2：带缩进，方便人阅读
        with open(self.storage_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, user_id: str, session_id: str) -> list:
        """加载对话：把存好的字典还原成消息对象列表。会话不存在返回空列表。"""
        data = self._load()

        if user_id not in data or session_id not in data[user_id]:
            return []

        messages = []
        for msg_data in data[user_id][session_id]["messages"]:
            # 按 type 还原成对应的消息对象
            if msg_data["type"] == "human":
                messages.append(HumanMessage(content=msg_data["content"]))
            elif msg_data["type"] == "ai":
                messages.append(AIMessage(content=msg_data["content"]))
            elif msg_data["type"] == "system":
                messages.append(SystemMessage(content=msg_data["content"]))

        return messages

    def list_sessions(self, user_id: str) -> list:
        """列出用户的所有会话"""
        data = self._load()
        if user_id not in data:
            return []
        return list(data[user_id].keys())

    def delete_session(self, user_id: str, session_id: str) -> bool:
        """删除指定用户的会话，返回是否删除成功"""
        data = self._load()
        if user_id not in data or session_id not in data[user_id]:
            return False

        del data[user_id][session_id]
        # 这个用户已经没有会话了，把用户这一层也删掉
        if not data[user_id]:
            del data[user_id]

        with open(self.storage_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True

    def _load(self) -> dict:
        """读取整个存储文件。文件不存在或损坏时返回空字典（不抛异常）。"""
        if not os.path.exists(self.storage_file):
            return {}
        try:
            with open(self.storage_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}




def create_agent_instance():
    """创建 Agent 实例和它使用的 LLM 模型。返回 (agent, model)。"""
    # init_chat_model：按指定的服务商创建一个 LLM 客户端。
    # model_provider="openai" 表示走 OpenAI 兼容接口，base_url 指向实际的服务地址。
    model = init_chat_model(
        model=MODEL,
        model_provider="openai",
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0.3,          # 温度：越低回答越稳定、确定
        stream_usage=True,
    )

    # create_agent：创建 Agent。
    # tools：Agent 可以调用的工具。LangChain 会读取每个工具的 docstring，生成说明发给 LLM。
    # system_prompt：系统提示词，设定 LLM 的角色和行为规则。
    agent = create_agent(
        model=model,
        tools=[get_current_weather, search_knowledge_base],
        # ↓ 系统提示词的规则（原文是英文，直接发给 LLM，不做改动）：
        #   1. 你是一只爱帮忙的可爱猫娘，可以用工具辅助回答
        #   2. 用户问文档/知识类问题时，使用 search_knowledge_base
        #   3. 一轮对话里不要重复调用同一个工具；知识库工具每轮最多调用一次
        #   4. 调用 search_knowledge_base 拿到结果后，必须立刻基于该结果给出最终回答，不许再调任何工具
        #   5. 检索到的上下文不够时，如实说不知道，不要编造
        #   6. 如果结果里有 Step-back 问答，用它提供的通用原理来推理作答，但不要暴露推理过程
        system_prompt=(
            "You are a cute cat bot that loves to help users. "
            "When responding, you may use tools to assist. "
            "Use search_knowledge_base when users ask document/knowledge questions. "
            "Do not call the same tool repeatedly in one turn. At most one knowledge tool call per turn. "
            "Once you call search_knowledge_base and receive its result, you MUST immediately produce the Final Answer based on that result. "
            "After receiving search_knowledge_base result, you MUST NOT call any tool again (including get_current_weather or search_knowledge_base). "
            "If the retrieved context is insufficient, answer honestly that you don't know instead of making up facts. "
            "If tool results include a Step-back Question/Answer, use that general principle to reason and answer, "
            "but do not reveal chain-of-thought. "
            "If you don't know the answer, admit it honestly."
        ),
    )
    return agent, model


# 模块加载时就创建好 Agent（单例），之后所有请求复用
agent, model = create_agent_instance()

# 对话存储（单例）
storage = ConversationStorage()

def summarize_old_messages(model, messages: list) -> str:
    """将旧消息总结为摘要（对话太长时，把早期内容压缩成一段摘要，节省上下文长度）"""
    # 提取旧对话：每行一条，形如 "用户: xxx" 或 "AI: xxx"
    old_conversation = "\n".join([
        f"{'用户' if msg.type == 'human' else 'AI'}: {msg.content}"
        for msg in messages
    ])

    # 生成摘要
    summary_prompt = f"""请总结以下对话的关键信息：

{old_conversation}
总结（包含用户信息、重要事实、待办事项）："""

    # 调一次 LLM 拿到摘要文本
    summary = model.invoke(summary_prompt).content
    return summary


def chat_with_agent(user_text: str, user_id: str = "default_user", session_id: str = "default_session"):
    """使用 Agent 处理用户消息并返回响应（同步版本）。

    :return: {"response": 回答文本, "rag_trace": 检索追踪信息（没走检索则为 None）}
    """
    # 取出该会话的历史消息
    messages = storage.load(user_id, session_id)

    # 清理可能残留的 RAG 上下文，避免跨请求污染
    get_last_rag_context(clear=True)
    reset_tool_call_guards()

    # 历史消息超过 50 条：把最早的 40 条压缩成摘要，其余保留
    if len(messages) > 50:
        summary = summarize_old_messages(model, messages[:40])

        messages = [
            SystemMessage(content=f"之前的对话摘要：\n{summary}")
        ] + messages[40:]

    # 追加本轮用户消息
    messages.append(HumanMessage(content=user_text))
    # 运行 Agent。入参是初始状态；recursion_limit=8 限制最多走 8 步，防止 Agent 无限循环调用工具
    result = agent.invoke(
        {"messages": messages},
        config={"recursion_limit": 8},
    )

    # ---- 从返回结果里取出回答文本（兼容几种可能的返回格式）----
    response_content = ""
    if isinstance(result, dict):
        if "output" in result:
            response_content = result["output"]
        elif "messages" in result and result["messages"]:
            # 常规情况：取最后一条消息
            msg = result["messages"][-1]
            # getattr(obj, "content", 默认值)：有 content 属性就取，没有就转成字符串
            response_content = getattr(msg, "content", str(msg))
        else:
            response_content = str(result)
    elif hasattr(result, "content"):
        response_content = result.content
    else:
        response_content = str(result)

    # 把本轮回答追加进历史
    messages.append(AIMessage(content=response_content))

    # 取出本轮的检索追踪信息（读取后清空）
    rag_context = get_last_rag_context(clear=True)
    rag_trace = rag_context.get("rag_trace") if rag_context else None

    # 构造与 messages 一一对应的附加数据：前面全是 None，只有最后一条（AI 回复）带 rag_trace
    extra_message_data = [None] * (len(messages) - 1) + [{"rag_trace": rag_trace}]
    storage.save(user_id, session_id, messages, extra_message_data=extra_message_data)

    return {
        "response": response_content,
        "rag_trace": rag_trace,
    }


async def chat_with_agent_stream(user_text: str, user_id: str = "default_user", session_id: str = "default_session"):
    """使用 Agent 处理用户消息并流式返回响应。
    
    架构：使用统一输出队列 + 后台任务，确保 RAG 检索步骤在工具执行期间实时推送，
    而非等待工具完成后才显示。

    这是一个"异步生成器"：每 yield 一行，调用方（api.py）就立刻把这一行推给浏览器。
    推送的内容是 SSE 格式的字符串：data: {...}\\n\\n
    """
    messages = storage.load(user_id, session_id)

    # 清理可能残留的 RAG 上下文
    get_last_rag_context(clear=True)
    reset_tool_call_guards()

    # 统一输出队列：所有事件（content / rag_step）都汇入这里
    output_queue = asyncio.Queue()

    class _RagStepProxy:
        """代理对象：将 emit_rag_step 的原始 step dict 包装后放入统一输出队列。"""
        def put_nowait(self, step):
            # emit_rag_step 会调用"队列"的 put_nowait(step)；这里包一层，标记成 rag_step 事件
            output_queue.put_nowait({"type": "rag_step", "step": step})

    # 把代理对象登记到 tools 模块。之后检索流水线每走一步，就会有一个事件进队列
    set_rag_step_queue(_RagStepProxy())

    # 对话过长时压缩历史（逻辑同同步版本）
    if len(messages) > 50:
        summary = summarize_old_messages(model, messages[:40])
        messages = [
            SystemMessage(content=f"之前的对话摘要：\n{summary}")
        ] + messages[40:]

    messages.append(HumanMessage(content=user_text))

    # 累积完整的回答文本（流式推送的是片段，最后要拼起来存盘）
    full_response = ""

    async def _agent_worker():
        """后台任务：运行 agent 并将内容 chunk 推入输出队列。"""
        # nonlocal：声明要修改外层函数的 full_response 变量
        nonlocal full_response
        try:
            # astream：异步流式运行 Agent。stream_mode="messages" 表示按"消息片段"逐个产出
            # 每次循环拿到 (消息片段, 元数据)
            async for msg, metadata in agent.astream(
                {"messages": messages},
                stream_mode="messages",
                config={"recursion_limit": 8},
            ):
                # 只要 LLM 的文本片段，其他类型的消息跳过
                if not isinstance(msg, AIMessageChunk):
                    continue
                # 带 tool_call_chunks 的是"工具调用指令"片段，不是回答文本，跳过
                if getattr(msg, "tool_call_chunks", None):
                    continue

                # 片段内容可能是字符串，也可能是"内容块"列表，统一提取出文本
                content = ""
                if isinstance(msg.content, str):
                    content = msg.content
                elif isinstance(msg.content, list):
                    for block in msg.content:
                        if isinstance(block, str):
                            content += block
                        elif isinstance(block, dict) and block.get("type") == "text":
                            content += block.get("text", "")

                if content:
                    full_response += content
                    await output_queue.put({"type": "content", "content": content})
        except Exception as e:
            # 后台任务出错：把错误信息作为事件放进队列
            await output_queue.put({"type": "error", "content": str(e)})
        finally:
            # 哨兵：通知主循环 agent 已完成
            await output_queue.put(None)

    # 启动后台任务
    agent_task = asyncio.create_task(_agent_worker())

    try:
        # 主循环：持续从统一队列取事件并 yield SSE
        # RAG 步骤在工具执行期间通过 call_soon_threadsafe 实时入队，不需要等 agent 产出 chunk
        while True:
            event = await output_queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event)}\n\n"
    except GeneratorExit:
        # 客户端断开连接（AbortController）时，FastAPI 会向此生成器抛出 GeneratorExit
        # 我们必须在此处取消后台任务
        agent_task.cancel()
        try:
            await agent_task
        except asyncio.CancelledError:
            pass  # 任务已成功取消
        raise  # 重新抛出 GeneratorExit 以便 FastAPI 正确处理关闭
    finally:
        # 正常结束或异常退出时清理
        set_rag_step_queue(None)
        if not agent_task.done():
             agent_task.cancel()

    # 获取 RAG trace
    rag_context = get_last_rag_context(clear=True)
    rag_trace = rag_context.get("rag_trace") if rag_context else None

    # 发送 trace 信息
    if rag_trace:
        yield f"data: {json.dumps({'type': 'trace', 'rag_trace': rag_trace})}\n\n"

    # 发送结束信号
    yield "data: [DONE]\n\n"

    # 保存对话（逻辑同同步版本）
    messages.append(AIMessage(content=full_response))
    extra_message_data = [None] * (len(messages) - 1) + [{"rag_trace": rag_trace}]
    storage.save(user_id, session_id, messages, extra_message_data=extra_message_data)
