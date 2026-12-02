"""文档向量化并写入 Milvus - 支持密集+稀疏向量

入库链路的最后一步（上游：document_loader 分块 → 这里向量化并落库）：
    L3 叶子块列表 → 更新 BM25 统计 → 生成稠密向量 + 稀疏向量 → 按批次写入 Milvus
"""
from embedding import EmbeddingService, embedding_service as _default_embedding_service
from milvus_client import MilvusManager


class MilvusWriter:
    """文档向量化并写入 Milvus 服务 - 支持混合检索"""

    def __init__(self, embedding_service: EmbeddingService = None, milvus_manager: MilvusManager = None):
        # 依赖注入：外部传了就用传进来的，没传就用默认的全局实例。
        # api.py 里传入了共享的 embedding_service，保证 BM25 词表全局只有一份。
        self.embedding_service = embedding_service or _default_embedding_service
        self.milvus_manager = milvus_manager or MilvusManager()

    def write_documents(self, documents: list[dict], batch_size: int = 50):
        """
        批量写入文档到 Milvus（同时生成密集和稀疏向量）
        :param documents: 文档列表
        :param batch_size: 批次大小
        """
        if not documents:
            return

        # 确保表存在
        self.milvus_manager.init_collection()

        # 第一步：先把这批文本全部登记进 BM25 统计（总文档数、词频等）。
        # 必须先做这一步再去生成稀疏向量——因为算 BM25 分数（IDF）时要用到"包含本批文档在内"的统计。
        all_texts = [doc["text"] for doc in documents]
        self.embedding_service.increment_add_documents(all_texts)

        # 第二步：分批向量化并写入。分批是为了控制内存和单次请求体积。
        # range(0, total, batch_size) 产生 0, 50, 100, ...；documents[i:i+50] 是"切片"，取第 i 到 i+49 个
        total = len(documents)
        for i in range(0, total, batch_size):
            batch = documents[i:i + batch_size]
            texts = [doc["text"] for doc in batch]

            # 同时生成密集向量和稀疏向量
            dense_embeddings, sparse_embeddings = self.embedding_service.get_all_embeddings(texts)

            # 组装成 Milvus 的行数据：每行一个字典，key 对应 schema 字段名。
            # zip(batch, dense_embeddings, sparse_embeddings) 把"块 / 稠密向量 / 稀疏向量"三者按顺序一一配对。
            # doc.get("x", 默认值)：字段不存在时用默认值（相当于 Java 的 map.getOrDefault）
            insert_data = [
                {
                    "dense_embedding": dense_emb,
                    "sparse_embedding": sparse_emb,
                    "text": doc["text"],
                    "filename": doc["filename"],
                    "file_type": doc["file_type"],
                    "file_path": doc.get("file_path", ""),
                    "page_number": doc.get("page_number", 0),
                    "chunk_idx": doc.get("chunk_idx", 0),
                    "chunk_id": doc.get("chunk_id", ""),
                    "parent_chunk_id": doc.get("parent_chunk_id", ""),
                    "root_chunk_id": doc.get("root_chunk_id", ""),
                    "chunk_level": doc.get("chunk_level", 0),
                }
                for doc, dense_emb, sparse_emb in zip(batch, dense_embeddings, sparse_embeddings)
            ]

            self.milvus_manager.insert(insert_data)
