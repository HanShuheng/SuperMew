"""Milvus 客户端 —— 向量数据库的连接、建表、增删查、混合检索。

【Milvus 是什么】
    专门存"向量"并做"相似度检索"的数据库。用 MySQL 类比：
        Database      ≈ Database（本项目用默认的 default）
        Collection    ≈ Table（本项目是 embeddings_collection）
        Schema 字段   ≈ 列（见 init_collection）
        query()       ≈ SELECT ... WHERE（按普通字段精确过滤，用法和 SQL 几乎一样）
        search()      ≈ SELECT ... ORDER BY 与查询向量的相似度 DESC LIMIT k（Milvus 独有）
    普通数据库做"找最相似的 k 条向量"只能全表扫描、逐条算距离；
    Milvus 用专门的向量索引（ANN 索引）把它优化成毫秒级。

【本项目的表结构】（见 init_collection）
    id / dense_embedding / sparse_embedding / text / filename / file_type / file_path /
    page_number / chunk_idx / chunk_id / parent_chunk_id / root_chunk_id / chunk_level
    只存 L3 叶子块；L1 / L2 父块存在 parent_chunk_store.py（本地 JSON）。

【两种检索方式】
    hybrid_retrieve  混合检索：稠密向量 + 稀疏向量各查一路，用 RRF 融合（正常走这条）
    dense_retrieve   只用稠密向量（混合检索失败时的降级方案）
"""
import os
from dotenv import load_dotenv
from pymilvus import MilvusClient, DataType, AnnSearchRequest, RRFRanker

load_dotenv()

# Milvus 单次 query 的 limit 上限（超出会报 invalid max query result window）
QUERY_MAX_LIMIT = 16384


class MilvusManager:
    """Milvus 连接和集合管理 - 支持混合检索"""

    def __init__(self):
        # 配置从环境变量读取（.env 里的 MILVUS_HOST / MILVUS_PORT / MILVUS_COLLECTION）
        self.host = os.getenv("MILVUS_HOST", "localhost")
        self.port = os.getenv("MILVUS_PORT", "19530")
        self.collection_name = os.getenv("MILVUS_COLLECTION", "embeddings_collection")
        # 创建客户端连接对象，地址形如 http://127.0.0.1:19530
        self.client = MilvusClient(uri=f"http://{self.host}:{self.port}")

    def init_collection(self, dense_dim: int | None = None):
        """
        初始化 Milvus 集合 - 同时支持密集向量和稀疏向量
        :param dense_dim: 密集向量维度；默认读环境变量 DENSE_EMBEDDING_DIM（本地 BAAI/bge-m3 为 1024）

        相当于 MySQL 的 "CREATE TABLE IF NOT EXISTS embeddings_collection (...)"：
        表已存在就什么都不做，不存在才建表 + 建索引。
        """
        if dense_dim is None:
            dense_dim = int(os.getenv("DENSE_EMBEDDING_DIM", "1024"))
        if not self.client.has_collection(self.collection_name):
            # auto_id=True：主键自增（相当于 AUTO_INCREMENT），插入时不用传 id
            # enable_dynamic_field=True：允许写入 schema 里没定义的字段
            schema = self.client.create_schema(auto_id=True, enable_dynamic_field=True)

            # 主键
            schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)

            # 密集向量（来自 embedding 模型）
            # FLOAT_VECTOR：定长浮点向量，dim 必须和 embedding 模型输出维度一致
            schema.add_field("dense_embedding", DataType.FLOAT_VECTOR, dim=dense_dim)

            # 稀疏向量（来自 BM25）
            # SPARSE_FLOAT_VECTOR：变长稀疏向量，不需要指定 dim
            schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)

            # 文本和元数据字段
            # VARCHAR 需要指定 max_length；INT64 相当于 BIGINT
            schema.add_field("text", DataType.VARCHAR, max_length=2000)
            schema.add_field("filename", DataType.VARCHAR, max_length=255)
            schema.add_field("file_type", DataType.VARCHAR, max_length=50)
            schema.add_field("file_path", DataType.VARCHAR, max_length=1024)
            schema.add_field("page_number", DataType.INT64)
            schema.add_field("chunk_idx", DataType.INT64)

            # Auto-merging 所需层级字段
            schema.add_field("chunk_id", DataType.VARCHAR, max_length=512)
            schema.add_field("parent_chunk_id", DataType.VARCHAR, max_length=512)
            schema.add_field("root_chunk_id", DataType.VARCHAR, max_length=512)
            schema.add_field("chunk_level", DataType.INT64)

            # 为两种向量分别创建索引
            # 向量索引不是 B+ 树，而是专门做"近似最近邻搜索"（ANN）的数据结构
            index_params = self.client.prepare_index_params()

            # 密集向量索引 - 使用 HNSW（更适合混合检索）
            # HNSW：分层的图索引。查找时在图上逐跳逼近目标，不用和所有向量逐一比较。
            #   metric_type="IP"：相似度用内积（点积）。向量已归一化，所以等价于余弦相似度。
            #   M=16：每个节点在图里的连接数，越大越准、越占内存。
            #   efConstruction=256：建索引时的搜索宽度，越大建得越慢、质量越高。
            index_params.add_index(
                field_name="dense_embedding",
                index_type="HNSW",
                metric_type="IP",
                params={"M": 16, "efConstruction": 256}
            )

            # 稀疏向量索引
            # SPARSE_INVERTED_INDEX：倒排索引（和全文检索的原理一样，按"词 → 文档列表"组织）。
            #   drop_ratio_build=0.2：建索引时丢弃 20% 的小权重值，省空间。
            index_params.add_index(
                field_name="sparse_embedding",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.2}
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params
            )

    def insert(self, data: list[dict]):
        """插入数据到 Milvus。data 是字典列表，每个字典的 key 对应 schema 字段名。"""
        return self.client.insert(self.collection_name, data)

    def query(
        self,
        filter_expr: str = "",
        output_fields: list[str] = None,
        limit: int = 10000,
        offset: int = 0,
    ):
        """查询数据。limit 不宜超过 QUERY_MAX_LIMIT。

        相当于 SELECT <output_fields> FROM <collection> WHERE <filter_expr> LIMIT <limit> OFFSET <offset>。
        filter_expr 是 Milvus 的表达式语法，例如：filename == "a.pdf"  或  chunk_level == 3。
        注意：这是精确过滤，不做向量相似度计算。相似度检索用下面的 hybrid_retrieve / dense_retrieve。
        """
        return self.client.query(
            collection_name=self.collection_name,
            filter=filter_expr,
            output_fields=output_fields or ["filename", "file_type"],
            limit=min(limit, QUERY_MAX_LIMIT),
            offset=offset,
        )

    def query_all(self, filter_expr: str = "", output_fields: list[str] | None = None) -> list:
        """分页拉取匹配 filter 的全部行，避免单次 limit 超过服务端窗口。"""
        fields = output_fields or ["filename", "file_type"]
        out: list = []
        offset = 0
        while True:
            batch = self.client.query(
                collection_name=self.collection_name,
                filter=filter_expr,
                output_fields=fields,
                limit=QUERY_MAX_LIMIT,
                offset=offset,
            )
            if not batch:
                break
            out.extend(batch)
            # 不满一页说明已经取完
            if len(batch) < QUERY_MAX_LIMIT:
                break
            offset += len(batch)
        return out

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[dict]:
        """根据 chunk_id 批量查询分块（用于 Auto-merging 拉取父块）"""
        ids = [item for item in chunk_ids if item]
        if not ids:
            return []
        # 拼出表达式：chunk_id in ["a", "b", "c"]   （相当于 SQL 的 IN (...)）
        quoted_ids = ", ".join([f'"{item}"' for item in ids])
        filter_expr = f"chunk_id in [{quoted_ids}]"
        return self.query(
            filter_expr=filter_expr,
            output_fields=[
                "text",
                "filename",
                "file_type",
                "page_number",
                "chunk_id",
                "parent_chunk_id",
                "root_chunk_id",
                "chunk_level",
                "chunk_idx",
            ],
            limit=len(ids),
        )

    def hybrid_retrieve(
        self,
        dense_embedding: list[float],
        sparse_embedding: dict,
        top_k: int = 5,
        rrf_k: int = 60,     # RRF 的参数 k，可调节
        filter_expr: str = "",
    ) -> list[dict]:
        """
        混合检索 - 使用 RRF 融合密集向量和稀疏向量的检索结果

        流程：
            ① 稠密向量在 HNSW 索引上查一路       → [A, C, B, ...]（按语义相似度排）
            ② 稀疏向量在倒排索引上查另一路       → [B, D, A, ...]（按关键词匹配度排）
            ③ RRF 把两份"排名"合并成一份        → 最终 top_k 条
        两路的分数量纲不同（余弦相似度 vs BM25 分数），不能直接相加；
        RRF（Reciprocal Rank Fusion）只用"名次"不用"分数"：每个文档的融合分 = Σ 1 / (k + 名次)，
        所以在两路都靠前的文档会胜出。

        :param dense_embedding: 密集向量
        :param sparse_embedding: 稀疏向量 {index: value, ...}
        :param top_k: 返回结果数量
        :param rrf_k: RRF 算法参数 k，默认60
        :return: 检索结果列表
        """
        output_fields = [
            "text",
            "filename",
            "file_type",
            "page_number",
            "chunk_id",
            "parent_chunk_id",
            "root_chunk_id",
            "chunk_level",
            "chunk_idx",
        ]

        # 密集向量搜索请求
        # limit=top_k * 2：每路多取一倍，给融合留余量
        # params 里的 ef=64：HNSW 查询时的搜索宽度，越大越准、越慢
        # expr：过滤条件（例如只搜叶子块 chunk_level == 3）
        dense_search = AnnSearchRequest(
            data=[dense_embedding],
            anns_field="dense_embedding",
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=top_k * 2,  # 多取一些用于融合
            expr=filter_expr,
        )

        # 稀疏向量搜索请求
        # drop_ratio_search=0.2：查询时忽略 20% 的小权重值，加速
        sparse_search = AnnSearchRequest(
            data=[sparse_embedding],
            anns_field="sparse_embedding",
            param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
            limit=top_k * 2,
            expr=filter_expr,
        )

        # 使用 RRF 排序算法融合结果
        reranker = RRFRanker(k=rrf_k)

        # 返回值结构：因为可以一次查多个 query，所以是"列表的列表"，每个内层列表对应一个 query 的命中结果
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_search, sparse_search],
            ranker=reranker,
            limit=top_k,
            output_fields=output_fields
        )

        # 格式化返回结果
        # 注意：这里只传了一个查询向量，所以外层循环实际只会跑一轮
        # hybrid_search 返回的命中项是扁平字典，字段直接用 hit.get("xxx") 取
        formatted_results = []
        for hits in results:
            for hit in hits:
                formatted_results.append({
                    "id": hit.get("id"),
                    "text": hit.get("text", ""),
                    "filename": hit.get("filename", ""),
                    "file_type": hit.get("file_type", ""),
                    "page_number": hit.get("page_number", 0),
                    "chunk_id": hit.get("chunk_id", ""),
                    "parent_chunk_id": hit.get("parent_chunk_id", ""),
                    "root_chunk_id": hit.get("root_chunk_id", ""),
                    "chunk_level": hit.get("chunk_level", 0),
                    "chunk_idx": hit.get("chunk_idx", 0),
                    # distance 字段存的其实就是相似度分数（IP 度量下越大越相似）
                    "score": hit.get("distance", 0.0)
                })

        return formatted_results

    def dense_retrieve(self, dense_embedding: list[float], top_k: int = 5, filter_expr: str = "") -> list[dict]:
        """
        仅使用密集向量检索（降级模式，用于稀疏向量不可用时）
        """
        # 普通 search（单路）接口，只用 dense_embedding 一个向量字段
        results = self.client.search(
            collection_name=self.collection_name,
            data=[dense_embedding],
            anns_field="dense_embedding",
            search_params={"metric_type": "IP", "params": {"ef": 64}},
            limit=top_k,
            output_fields=[
                "text",
                "filename",
                "file_type",
                "page_number",
                "chunk_id",
                "parent_chunk_id",
                "root_chunk_id",
                "chunk_level",
                "chunk_idx",
            ],
            filter=filter_expr,
        )

        formatted_results = []
        # 和 hybrid_retrieve 的区别：search 返回的命中项把字段包在 "entity" 里，
        # 所以要 hit.get("entity", {}).get("xxx") 多取一层
        for hits in results:
            for hit in hits:
                formatted_results.append({
                    "id": hit.get("id"),
                    "text": hit.get("entity", {}).get("text", ""),
                    "filename": hit.get("entity", {}).get("filename", ""),
                    "file_type": hit.get("entity", {}).get("file_type", ""),
                    "page_number": hit.get("entity", {}).get("page_number", 0),
                    "chunk_id": hit.get("entity", {}).get("chunk_id", ""),
                    "parent_chunk_id": hit.get("entity", {}).get("parent_chunk_id", ""),
                    "root_chunk_id": hit.get("entity", {}).get("root_chunk_id", ""),
                    "chunk_level": hit.get("entity", {}).get("chunk_level", 0),
                    "chunk_idx": hit.get("entity", {}).get("chunk_idx", 0),
                    "score": hit.get("distance", 0.0)
                })

        return formatted_results

    def delete(self, filter_expr: str):
        """删除数据。相当于 DELETE FROM <collection> WHERE <filter_expr>"""
        return self.client.delete(
            collection_name=self.collection_name,
            filter=filter_expr
        )

    def has_collection(self) -> bool:
        """检查集合是否存在"""
        return self.client.has_collection(self.collection_name)

    def drop_collection(self):
        """删除集合（用于重建 schema）"""
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)
