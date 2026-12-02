"""文本向量化服务 —— 把文本变成向量。支持两种向量：稠密向量（语义）和稀疏向量（BM25 关键词）。

【为什么需要两种向量】—— RAG "混合检索"的两条腿
    稠密向量 Dense  ：由神经网络模型（默认 BAAI/bge-m3）生成，1024 个浮点数。
                      擅长"语义"——"故障"和"失效"意思相近，向量距离也近。
                      弱点：专有名词、编号、代码容易被"语义漂移"带偏。
    稀疏向量 Sparse ：由统计公式 BM25 计算得到（本项目手写实现，没有用任何机器学习库）。
                      擅长"关键词"——"不相交路径"这类术语必须精确命中。
                      弱点：换个说法就搜不到了。
    两路各查一遍再融合（见 milvus_client.hybrid_retrieve），互补短板。

【稀疏向量长什么样】
    用字典表示：{词表列号: 分数}，只有出现的词才有值，其余维度全是 0，所以叫"稀疏"。
    例：{0: 1.83, 1: 0.92} 表示"第 0 维分数 1.83，第 1 维分数 0.92"。
    列号由下面的"词表 _vocab"统一分配，每个词一个固定列号。

【BM25 统计为什么要持久化】
    BM25 的 IDF 依赖整个语料库的统计（总共多少篇文档、每个词出现在多少篇里）。
    这些统计存在 data/bm25_state.json，必须和 Milvus 里的数据保持同步：
        入库时 → increment_add_documents     统计增加
        删除时 → increment_remove_documents  统计扣减
    如果两者不一致，IDF 就失真了。这也是为什么清空知识库必须"Milvus + 状态文件"一起清。

【进程内单例】
    文件末尾的 embedding_service 是全局唯一实例。FastAPI 并发处理请求时，
    入库和检索必须共用同一份词表和统计（查询向量的列号必须和库里的一致），所以用线程锁保护。

【BM25 公式】（见 _sparse_vector_for_text_unlocked）
    score = IDF × tf×(k1+1) / (tf + k1×(1 − b + b×doc_len/avg_len))
      IDF        逆文档频率：越少文档出现的词越"值钱"
      tf         词频：该词在这篇文档里出现的次数
      k1 = 1.5   控制词频的饱和速度（出现 10 次不代表相关度是 10 倍）
      b  = 0.75  长度归一化强度：长文档天然词多，不能因为它长就占便宜
"""
import json
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

# 把 .env 文件里的配置加载进环境变量，之后 os.getenv(...) 才能读到
load_dotenv()

# BM25 状态文件默认路径：<项目根>/data/bm25_state.json（可用环境变量 BM25_STATE_PATH 覆盖）
_DEFAULT_STATE_PATH = Path(__file__).resolve().parent.parent / "data" / "bm25_state.json"


def _create_dense_embedder() -> HuggingFaceEmbeddings:
    """创建稠密向量模型。模型在本地运行（默认 CPU），首次加载 bge-m3 需要一点时间。"""
    model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    device = os.getenv("EMBEDDING_DEVICE", "cpu")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        # normalize_embeddings=True：把向量归一化成单位长度。
        # 归一化后"点积"与"余弦相似度"数值相同，所以 Milvus 索引用 IP（内积）度量即可。
        encode_kwargs={"normalize_embeddings": True},
    )


class EmbeddingService:
    """文本向量化服务 - 密集向量本地模型 + BM25 稀疏向量（持久化统计）"""

    def __init__(self, state_path: Path | str | None = None):
        # 稠密向量模型：构造时加载一次，之后反复使用
        self._embedder = _create_dense_embedder()
        # 状态文件路径：优先用构造参数 → 其次环境变量 → 最后默认路径
        self._state_path = Path(state_path or os.getenv("BM25_STATE_PATH", _DEFAULT_STATE_PATH))
        # 线程锁：保护下面的 BM25 统计变量，防止并发请求同时读写造成数据错乱
        self._lock = threading.Lock()

        # BM25 参数
        self.k1 = 1.5
        self.b = 0.75

        # ---- BM25 统计状态（与 bm25_state.json 的字段一一对应）----
        self._vocab: dict[str, int] = {}        # 词表：词 → 列号（决定占稀疏向量的第几维）
        self._vocab_counter = 0                 # 列号发号器：新词用当前值，然后 +1
        self._doc_freq: Counter[str] = Counter()  # 文档频率 df：每个词出现在多少篇 chunk 里（算 IDF 用）
        self._total_docs = 0                    # 文档总数 N（以 chunk 计）
        self._sum_token_len = 0                 # 所有文档的 token 总数（算平均长度用）
        self._avg_doc_len = 1.0                 # 平均文档长度（初始 1.0 是为了避免除零）

        # 启动时从磁盘恢复上一次的统计
        self._load_state()

    def _recompute_avg_len(self) -> None:
        """重新计算平均文档长度（没有文档时保持 1.0）"""
        self._avg_doc_len = (
            self._sum_token_len / self._total_docs if self._total_docs > 0 else 1.0
        )

    def _load_state(self) -> None:
        """从 bm25_state.json 恢复统计。文件不存在 / 内容损坏 / 版本不符，都当作空状态，不报错。"""
        path = self._state_path
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        # 只认 version=1 的格式，其他版本忽略
        if raw.get("version") != 1:
            return
        self._vocab = {str(k): int(v) for k, v in raw.get("vocab", {}).items()}
        self._doc_freq = Counter({str(k): int(v) for k, v in raw.get("doc_freq", {}).items()})
        self._total_docs = int(raw.get("total_docs", 0))
        self._sum_token_len = int(raw.get("sum_token_len", 0))
        # 列号发号器从"当前最大列号 + 1"继续，保证不和已有词重复
        if self._vocab:
            self._vocab_counter = max(self._vocab.values()) + 1
        else:
            self._vocab_counter = 0
        self._recompute_avg_len()

    def _persist_unlocked(self) -> None:
        """把当前统计写回磁盘。约定：调用方必须已经持有 self._lock（所以叫 unlocked）。"""
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "total_docs": self._total_docs,
            "sum_token_len": self._sum_token_len,
            "vocab": self._vocab,
            "doc_freq": dict(self._doc_freq),
        }
        # 先写临时文件，再用 replace 原子替换正式文件。
        # 防止写一半时进程崩溃，把状态文件写坏。
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._state_path)

    def _persist(self) -> None:
        """加锁版的持久化"""
        with self._lock:
            self._persist_unlocked()

    def increment_add_documents(self, texts: list[str]) -> None:
        """
        将每个 text 视为 BM25 中的一篇文档（与当前 chunk 写入粒度一致），增量更新 N / df / 长度和。
        在向量写入 Milvus 之前调用（见 milvus_writer.write_documents）。
        """
        if not texts:
            return
        with self._lock:
            for text in texts:
                tokens = self.tokenize(text)
                doc_len = len(tokens)
                self._sum_token_len += doc_len      # 累加 token 总数
                self._total_docs += 1               # 文档总数 +1
                # set(tokens) 去重：同一个词在一篇文档里出现多次，df 只 +1
                for token in set(tokens):
                    if token not in self._vocab:
                        # 新词：分配一个新的列号
                        self._vocab[token] = self._vocab_counter
                        self._vocab_counter += 1
                    self._doc_freq[token] += 1
            self._recompute_avg_len()
            self._persist_unlocked()

    def increment_remove_documents(self, texts: list[str]) -> None:
        """
        从语料统计中移除与 increment_add_documents 对称的文档集合（如删除某文件的全部 chunk 文本）。
        词表索引不回收，避免与 Milvus 中仍可能存在的旧稀疏向量维度冲突。

        （补充说明"为什么不回收列号"：Milvus 里已有的稀疏向量是按旧列号存的。
          如果把删掉的词的列号回收、再分配给新词，同一个列号就会"旧向量里是 A 词、新向量里是 B 词"，
          检索直接错乱。所以词表只增不减，代价是状态文件会略大一点。）
        """
        if not texts:
            return
        with self._lock:
            for text in texts:
                tokens = self.tokenize(text)
                doc_len = len(tokens)
                # max(0, ...) 兜底：统计有出入时不至于减成负数
                self._sum_token_len = max(0, self._sum_token_len - doc_len)
                self._total_docs = max(0, self._total_docs - 1)
                for token in set(tokens):
                    if token not in self._doc_freq:
                        continue
                    self._doc_freq[token] -= 1
                    # 一个词的 df 减到 0 就从表里删掉；但注意 _vocab 里它的列号保留
                    if self._doc_freq[token] <= 0:
                        del self._doc_freq[token]
            self._recompute_avg_len()
            self._persist_unlocked()

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """调用本地模型批量生成稠密向量。输入 N 段文本，返回 N 个 1024 维浮点数组。"""
        if not texts:
            return []
        try:
            return self._embedder.embed_documents(texts)
        except Exception as e:
            # `raise ... from e`：抛出新异常的同时保留原始异常，打印堆栈时能看到因果链
            raise Exception(f"本地嵌入模型调用失败: {str(e)}") from e

    def tokenize(self, text: str) -> list[str]:
        """中英混合分词。规则很朴素：中文逐字切、英文按整词切，其他字符（数字/标点）丢弃。

        例："容错通信" → ["容", "错", "通", "信"]
            "RAG 检索" → ["rag", "检", "索"]

        这是一个简化实现：没有用 jieba 之类的分词库，"北京"会被拆成"北" + "京"。
        单字粒度召回率高但精度略糙，是可以动手改进的地方（比如换成 jieba 分词对比效果）。
        """
        text = text.lower()
        tokens = []
        chinese_pattern = re.compile(r"[\u4e00-\u9fff]")   # 中文字符的 Unicode 区间
        english_pattern = re.compile(r"[a-zA-Z]+")          # 连续英文字母 = 一个单词
        i = 0
        while i < len(text):
            char = text[i]
            if chinese_pattern.match(char):
                tokens.append(char)        # 中文：一个字一个 token
                i += 1
            elif english_pattern.match(char):
                # 英文：从当前位置 greedy 匹配出整个单词
                match = english_pattern.match(text[i:])
                if match:
                    tokens.append(match.group())
                    i += len(match.group())
            else:
                i += 1                     # 其他字符直接跳过
        return tokens

    def _sparse_vector_for_text_unlocked(self, text: str) -> tuple[dict, bool]:
        """为一段文本计算 BM25 稀疏向量（调用方必须已经持有 self._lock）。

        :return: (稀疏向量 {列号: 分数}, 词表是否新增了词)
        """
        tokens = self.tokenize(text)
        doc_len = len(tokens)
        tf = Counter(tokens)                     # 词频：每个词在本段文本中出现几次
        sparse_vector: dict[int, float] = {}
        vocab_changed = False
        n = max(self._total_docs, 0)             # 文档总数 N
        avg = max(self._avg_doc_len, 1.0)        # 平均文档长度

        for token, freq in tf.items():
            # 没见过的词就地登记进词表（查询时遇到新词也会加进去，并标记需要持久化）
            if token not in self._vocab:
                self._vocab[token] = self._vocab_counter
                self._vocab_counter += 1
                vocab_changed = True

            idx = self._vocab[token]
            df = self._doc_freq.get(token, 0)
            # IDF（逆文档频率）。语料里没出现过的词走第一个分支；
            # 第二个分支里的 "+1" 是为了保证 IDF 恒为正。
            if df == 0:
                idf = math.log((n + 1) / 1)
            else:
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)

            # BM25 词频部分：分子随 tf 线性增长，分母让它"饱和"
            numerator = freq * (self.k1 + 1)
            denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / avg)
            score = idf * numerator / denominator
            if score > 0:
                sparse_vector[idx] = float(score)

        return sparse_vector, vocab_changed

    def get_sparse_embedding(self, text: str) -> dict:
        """生成单条文本的稀疏向量（查询时用）。"""
        with self._lock:
            sparse_vector, vocab_changed = self._sparse_vector_for_text_unlocked(text)
            if vocab_changed:
                self._persist_unlocked()       # 查询带进了新词，也要落盘
        return sparse_vector

    def get_sparse_embeddings(self, texts: list[str]) -> list[dict]:
        """批量生成稀疏向量（入库时用）。整批只持久化一次。"""
        if not texts:
            return []
        with self._lock:
            out: list[dict] = []
            any_new_vocab = False
            for text in texts:
                sparse_vector, vocab_changed = self._sparse_vector_for_text_unlocked(text)
                out.append(sparse_vector)
                any_new_vocab = any_new_vocab or vocab_changed
            if any_new_vocab:
                self._persist_unlocked()
        return out

    def get_all_embeddings(self, texts: list[str]) -> tuple[list[list[float]], list[dict]]:
        """同时生成稠密向量和稀疏向量。返回 (稠密向量列表, 稀疏向量列表)，顺序与输入一致。"""
        dense_embeddings = self.get_embeddings(texts)
        sparse_embeddings = self.get_sparse_embeddings(texts)
        return dense_embeddings, sparse_embeddings


# 全进程唯一实例：写入与检索共用同一份 BM25 持久化状态
# 注意：这一行在"被 import 时"就会执行，也就是会立刻加载 bge-m3 模型并读取 bm25_state.json
embedding_service = EmbeddingService()
