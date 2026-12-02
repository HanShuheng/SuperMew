# 测试脚本：验证本地 Embedding 模型能否正常加载并生成向量。
# 运行方式：uv run test_embedding.py
from langchain_huggingface import HuggingFaceEmbeddings

# 加载 bge-m3 模型。这里没有指定 device，默认用 CPU；
# 也没有开启离线模式，所以运行时会联网检查模型更新（模型文件首次运行时会自动下载）
embedding = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3"
)

# 测试
# embed_query：把一段文本转成向量（返回一个浮点数列表）
vec = embedding.embed_query("测试医疗RAG")
print("向量维度:", len(vec))  # 输出 1024 就是成功！
