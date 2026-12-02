# 临时脚本：打印 langchain 的版本号（用来确认 Python 环境是否正常）。
# 运行方式：uv run main.py
import langchain

print(langchain.__version__)