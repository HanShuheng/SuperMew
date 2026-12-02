"""评估脚本 —— 用 LangSmith 对整个 RAG 问答流程做批量效果评估。

【LangSmith 是什么】
    LangChain 官方的"观测与评估"平台。可以上传一批测试样例（数据集），
    让你的程序逐条跑一遍，再用自定义的评分函数给每个回答打分。

【这个脚本做了什么】
    ① 从 LangSmith 上名为 "RAG" 的数据集里取出测试样例（每条至少含 question 字段，可带参考答案）
    ② 对每个问题调用 chat_with_agent（完整的 Agent + RAG 流程），拿到回答
    ③ 用 custom_evaluator 给回答打分（通过 / 不通过）
    ④ 结果上传到 LangSmith，在网页上查看

【运行前提】
    - 环境变量里配置好 LangSmith 的 API Key 等配置
    - LangSmith 上已经建好名为 "RAG" 的数据集
    - 后端依赖（LLM、Milvus、Embedding 模型）都可用
    运行方式：uv run test_langsmith_eval.py

【几个 Python 写法说明】
    importlib.import_module("agent")   用字符串名字导入模块，效果等同于 import agent，
                                        但可以等到运行到这一行时再导入
    sys.path                            Python 的"模块搜索路径"列表（类似 Java 的 classpath），
                                        往里加一个目录，Python 就能从那个目录找模块
    uuid4().hex                         生成一个随机 UUID 字符串，这里用来给每个样例造一个不重复的会话 id
"""
from typing import Any, Optional
import importlib
import os
import sys
from uuid import uuid4

from dotenv import load_dotenv
# langsmith 是 langchain 带进来的间接依赖，不需要单独安装
from langsmith import evaluate

# 将 backend 路径添加到 sys.path，以便导入你的 Agent 模块
# 这个脚本在项目根目录，而 agent.py 在 backend/ 下，所以要把 backend/ 加进搜索路径
backend_path = os.path.join(os.path.dirname(__file__), "backend")
if backend_path not in sys.path:
    sys.path.append(backend_path)

# 导入 agent 模块并取出 chat_with_agent 函数。
# 注意：这一行会触发 agent.py 的模块级代码——加载 Embedding 模型、创建 Agent，所以会比较慢
chat_with_agent = importlib.import_module("agent").chat_with_agent

load_dotenv()


def _extract_answer(outputs: Any) -> str:
    """从被评估函数的返回值里取出回答文本（兼容字典和带 outputs 属性的对象两种形式）"""
    if isinstance(outputs, dict):
        # 优先取真实最终回复字段
        answer = outputs.get("response") or outputs.get("answer") or outputs.get("output")
        return str(answer or "").strip()
    if hasattr(outputs, "outputs") and isinstance(outputs.outputs, dict):
        answer = (
            outputs.outputs.get("response")
            or outputs.outputs.get("answer")
            or outputs.outputs.get("output")
        )
        return str(answer or "").strip()
    return ""


def _extract_reference(reference_outputs: Optional[dict]) -> str:
    """从数据集样例里取出参考答案（没有则返回空串）"""
    if not isinstance(reference_outputs, dict):
        return ""
    for key in ("response", "answer", "output", "expected_answer"):
        value = reference_outputs.get(key)
        if value:
            return str(value).strip()
    return ""

# 1. Select your dataset
# LangSmith 上的数据集名称
dataset_name = "RAG"

# 2. Define an evaluator (评估最终答案，不评估检索块)
# 评分函数：返回 True 表示通过。两个参数由 LangSmith 框架传入：程序的输出、数据集里的参考答案
def custom_evaluator(run_outputs: dict, reference_outputs: dict) -> bool:
    answer = _extract_answer(run_outputs)
    if not answer:
        return False
    # 回答里出现了 "Retrieved Chunks:"，说明把"工具返回的原始检索结果"直接当成回答吐出来了，判为不通过
    if "Retrieved Chunks:" in answer:
        return False

    reference = _extract_reference(reference_outputs)
    # 没有参考答案：回答非空就算通过
    if not reference:
        return True

    # 有参考答案时，至少保证存在一定语义重合（使用字符集合重合率做轻量检查）
    # {ch for ch in answer if not ch.isspace()}：集合推导式，得到去掉空白字符后的字符集合
    answer_chars = {ch for ch in answer if not ch.isspace()}
    ref_chars = {ch for ch in reference if not ch.isspace()}
    if not answer_chars or not ref_chars:
        return False

    # 重合率 = 两者共有的字符数 / 参考答案的字符数，要求 >= 20%
    overlap = len(answer_chars & ref_chars) / max(1, len(ref_chars))
    return overlap >= 0.2

# 直接调用你现有的完整 Agent 流程作为评估对象
def target_function(inputs: dict) -> dict:
    """被评估的函数：输入数据集里的一条样例，输出程序的回答。"""
    question = inputs["question"]
    # 每条评估样本使用独立会话，避免上下文串扰
    session_id = f"langsmith_eval_{uuid4().hex}"
    result = chat_with_agent(
        user_text=question,
        user_id="langsmith_eval_user",
        session_id=session_id,
    )

    response_text = ""
    rag_trace = {}
    if isinstance(result, dict):
        response_text = str(result.get("response", "") or "")
        rag_trace = result.get("rag_trace", {}) or {}
    else:
        response_text = str(result)

    return {
        "response": response_text,
        "rag_trace": rag_trace,
    }

# 3. Run an evaluation
# For more info on evaluators, see: https://docs.langchain.com/langsmith/evaluation-concepts
# evaluate(被评估函数, 数据集, 评分函数列表, 实验名前缀)
evaluate(
    target_function,
    data=dataset_name,
    evaluators=[custom_evaluator],
    experiment_prefix="RAG Pipeline Real Evaluation"
)
