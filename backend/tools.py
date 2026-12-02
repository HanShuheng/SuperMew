"""工具层 —— Agent 可以调用的"工具"，以及把检索进度实时推给前端的机制。

【Agent 工具是什么】
    Agent（见 agent.py）自己不直接查数据库，而是通过"工具"来做。
    每个工具就是一个 Python 函数，加上 @tool 装饰器后注册给 Agent。
    LangChain 会把"函数名 + 文档字符串（docstring）+ 参数"打包成工具说明发给 LLM，
    LLM 根据说明判断该不该调用、传什么参数。

    注意：工具函数的文档字符串是有功能的——它会原样发给 LLM。
    所以 get_current_weather / search_knowledge_base 的 docstring 保持原样，不翻译、不扩写。

【本文件的全局状态】（模块级变量，相当于一组静态字段）
    _LAST_RAG_CONTEXT                 最近一次检索的追踪信息（rag_trace），Agent 取走后清空
    _KNOWLEDGE_TOOL_CALLS_THIS_TURN    本轮对话已调用知识库工具的次数（防止反复调用）
    _RAG_STEP_QUEUE / _RAG_STEP_LOOP  "检索进度"的推送通道（见 set_rag_step_queue）

【检索进度是怎么实时推给前端的】
    检索流水线（rag_pipeline.py）每走一步就调一次 emit_rag_step(...)。
    难点：检索在线程池里执行，而 asyncio.Queue 不是线程安全的，不能在工作线程里直接往队列放数据。
    解法：set_rag_step_queue 时先记下"事件循环"对象；emit_rag_step 用 loop.call_soon_threadsafe(...)
    把"往队列放数据"这个动作调度回事件循环所在的线程执行。
"""
from typing import Optional
import os
import requests
from dotenv import load_dotenv
# 下面 try/except 的两个分支是同一句，属于冗余写法，保持原样（不影响功能）
try:
    from langchain_core.tools import tool
except ImportError:
    from langchain_core.tools import tool

load_dotenv()

# 高德天气 API 的地址和 Key（从 .env 读取）
AMAP_WEATHER_API = os.getenv("AMAP_WEATHER_API")
AMAP_API_KEY = os.getenv("AMAP_API_KEY")

_LAST_RAG_CONTEXT = None
_KNOWLEDGE_TOOL_CALLS_THIS_TURN = 0
_RAG_STEP_QUEUE = None  # asyncio.Queue, set by agent before streaming
_RAG_STEP_LOOP = None   # asyncio loop, captured when setting queue


def _set_last_rag_context(context: dict):
    """记录最近一次检索的追踪信息（rag_trace），供 Agent 在回答完后取走。"""
    global _LAST_RAG_CONTEXT
    _LAST_RAG_CONTEXT = context


def get_last_rag_context(clear: bool = True) -> Optional[dict]:
    """获取最近一次 RAG 检索上下文，默认读取后清空。"""
    global _LAST_RAG_CONTEXT
    context = _LAST_RAG_CONTEXT
    if clear:
        _LAST_RAG_CONTEXT = None
    return context


def reset_tool_call_guards():
    """每轮对话开始时重置工具调用计数。"""
    global _KNOWLEDGE_TOOL_CALLS_THIS_TURN
    _KNOWLEDGE_TOOL_CALLS_THIS_TURN = 0


def set_rag_step_queue(queue):
    """设置 RAG 步骤队列，并捕获当前事件循环以便跨线程调度。

    :param queue: 接收检索步骤的对象，需要有 put_nowait(step) 方法；传 None 表示清空
    """
    global _RAG_STEP_QUEUE, _RAG_STEP_LOOP
    _RAG_STEP_QUEUE = queue
    if queue:
        import asyncio
        try:
            # 正常情况：当前就在事件循环里，直接拿到运行中的 loop
            _RAG_STEP_LOOP = asyncio.get_running_loop()
        except RuntimeError:
            # 不在事件循环里：退而取当前线程默认的 loop
            _RAG_STEP_LOOP = asyncio.get_event_loop()
    else:
        _RAG_STEP_LOOP = None


def emit_rag_step(icon: str, label: str, detail: str = ""):
    """向队列发送一个 RAG 检索步骤。支持跨线程安全调用。

    :param icon:  emoji 图标，如 "🔍"
    :param label: 步骤名称，如 "正在检索知识库..."
    :param detail: 补充说明文字
    """
    global _RAG_STEP_QUEUE, _RAG_STEP_LOOP
    # 队列没设置（比如非流式调用）就什么都不做
    if _RAG_STEP_QUEUE is not None and _RAG_STEP_LOOP is not None:
        step = {"icon": icon, "label": label, "detail": detail}
        try:
            if not _RAG_STEP_LOOP.is_closed():
                # call_soon_threadsafe(函数, 参数)：让"函数(参数)"在 loop 所在线程的下一次循环里执行。
                # 这里执行的就是 _RAG_STEP_QUEUE.put_nowait(step)
                _RAG_STEP_LOOP.call_soon_threadsafe(_RAG_STEP_QUEUE.put_nowait, step)
        except Exception:
            # 推送进度只是辅助功能，失败不影响检索本身
            pass


def get_current_weather(location: str, extensions: Optional[str] = "base") -> str:
    """获取天气信息"""
    # ---- 参数校验 ----
    if not location:
        return "location参数不能为空"
    if extensions not in ("base", "all"):
        return "extensions参数错误，请输入base或all"

    # ---- 配置检查 ----
    if not AMAP_WEATHER_API or not AMAP_API_KEY:
        return "天气服务未配置（缺少 AMAP_WEATHER_API 或 AMAP_API_KEY）"

    # 请求参数：extensions=base 查实时天气，all 查预报
    params = {
        "key": AMAP_API_KEY,
        "city": location,
        "extensions": extensions,
        "output": "json",
    }

    try:
        # timeout=10：10 秒超时
        resp = requests.get(AMAP_WEATHER_API, params=params, timeout=10)
        # HTTP 状态码不是 2xx 时抛异常
        resp.raise_for_status()
        data = resp.json()
        # 高德接口约定：status 为 "1" 才表示成功
        if data.get("status") != "1":
            return f"查询失败：{data.get('info', '未知错误')}"

        # ---- 实时天气 ----
        if extensions == "base":
            lives = data.get("lives", [])
            if not lives:
                return f"未查询到 {location} 的天气数据"
            w = lives[0]
            return (
                f"【{w.get('city', location)} 实时天气】\n"
                f"天气状况：{w.get('weather', '未知')}\n"
                f"温度：{w.get('temperature', '未知')}℃\n"
                f"湿度：{w.get('humidity', '未知')}%\n"
                f"风向：{w.get('winddirection', '未知')}\n"
                f"风力：{w.get('windpower', '未知')}级\n"
                f"更新时间：{w.get('reporttime', '未知')}"
            )

        # ---- 天气预报（只取今天的）----
        forecasts = data.get("forecasts", [])
        if not forecasts:
            return f"未查询到 {location} 的天气预报数据"
        f0 = forecasts[0]
        out = [f"【{f0.get('city', location)} 天气预报】", f"更新时间：{f0.get('reporttime', '未知')}", ""]
        today = (f0.get("casts") or [])[0] if f0.get("casts") else {}
        out += [
            "今日天气：",
            f"  白天：{today.get('dayweather','未知')}",
            f"  夜间：{today.get('nightweather','未知')}",
            f"  气温：{today.get('nighttemp','未知')}~{today.get('daytemp','未知')}℃",
        ]
        return "\n".join(out)

    # 分类型捕获异常，返回便于理解的提示（工具不抛异常，而是把错误当作"结果"返回给 LLM）
    except requests.exceptions.Timeout:
        return "错误：请求天气服务超时"
    except requests.exceptions.RequestException as e:
        return f"错误：天气服务请求失败 - {e}"
    except Exception as e:
        return f"错误：解析天气数据失败 - {e}"


# @tool("工具名")：把这个函数注册成 Agent 可调用的工具，括号里是工具名
@tool("search_knowledge_base")
def search_knowledge_base(query: str) -> str:
    """Search for information in the knowledge base using hybrid retrieval (dense + sparse vectors)."""
    # ↑ 这行 docstring 就是发给 LLM 的"工具说明"，保持原样、不要翻译。

    # ---- 防重复调用：本轮对话已经调用过一次，就直接拒绝，让 LLM 基于已有结果回答 ----
    global _KNOWLEDGE_TOOL_CALLS_THIS_TURN
    if _KNOWLEDGE_TOOL_CALLS_THIS_TURN >= 1:
        return (
            "TOOL_CALL_LIMIT_REACHED: search_knowledge_base has already been called once in this turn. "
            "Use the existing retrieval result and provide the final answer directly."
        )
    _KNOWLEDGE_TOOL_CALLS_THIS_TURN += 1

    # 延迟导入（在函数内 import）：rag_pipeline 依赖本文件的 emit_rag_step，
    # 放在模块顶部互相导入会造成循环导入，所以等到真正调用时再导入
    from rag_pipeline import run_rag_graph

    # 运行完整的 RAG 流水线（检索 → 评估 → 重写 → 再检索）。
    # 流水线内部每一步都会调 emit_rag_step，把进度实时推给前端。
    rag_result = run_rag_graph(query)

    # 取出最终结果和追踪信息（isinstance 判断类型，相当于 Java 的 instanceof）
    docs = rag_result.get("docs", []) if isinstance(rag_result, dict) else []
    rag_trace = rag_result.get("rag_trace", {}) if isinstance(rag_result, dict) else {}
    if rag_trace:
        # 暂存追踪信息：Agent 生成完回答后会取走它，随回答一起返回给前端
        _set_last_rag_context({"rag_trace": rag_trace})

    if not docs:
        return "No relevant documents found in the knowledge base."

    # 把检索到的块拼成文本。这个字符串就是"工具的返回值"，LLM 会读到它并据此生成回答
    formatted = []
    for i, result in enumerate(docs, 1):
        source = result.get("filename", "Unknown")
        page = result.get("page_number", "N/A")
        text = result.get("text", "")
        formatted.append(f"[{i}] {source} (Page {page}):\n{text}")

    return "Retrieved Chunks:\n" + "\n\n---\n\n".join(formatted)
