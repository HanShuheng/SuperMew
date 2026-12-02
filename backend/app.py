"""应用入口 —— 创建 FastAPI 实例并挂载前端静态文件。

启动方式（二选一）：
    python backend/app.py              # 直接运行本文件（走最下方的 __main__ 分支）
    uvicorn backend.app:app --reload   # 用 uvicorn 命令启动（支持热重载）

请求进入的完整链路（从外到内）：
    浏览器 → 本文件（FastAPI 实例）→ api.py（路由，相当于 Controller）→ agent.py（Agent 编排）
          → tools.py（工具）→ rag_pipeline.py（RAG 流水线）→ rag_utils.py / milvus_client.py（检索）

阅读顺序建议：app.py → api.py → schemas.py → agent.py → tools.py → rag_pipeline.py
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import os

# 导入同级模块 api.py。注意：本项目是"平级导入"（backend/ 不是 Python 包，没有 __init__.py），
# 所以必须以 backend/app.py 为入口启动，否则这里会报 ModuleNotFoundError。
import api as api_module

# BASE_DIR = 项目根目录（backend 的上一级）；FRONTEND_DIR = 前端三个静态文件所在目录
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def create_app() -> FastAPI:
    """工厂函数：构建 FastAPI 应用实例。好处是方便测试时创建独立实例。"""
    app = FastAPI(title="Cute Cat Bot API")

    # CORS 中间件：允许任意来源的跨域请求。
    # 开发期图省事写死 "*"；如果上线到公网，建议收紧为前端实际域名。
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 开发期用的"禁止缓存"中间件：对 html/js/css 响应追加 no-cache 头，
    # 避免改了前端代码后浏览器仍使用旧缓存。
    @app.middleware("http")
    async def _no_cache(request, call_next):
        # call_next(request) 把请求交给后续中间件/路由处理，拿到响应对象
        response = await call_next(request)
        path = request.url.path or ""
        if path == "/" or path.endswith((".html", ".js", ".css")):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    # 注册 api.py 里定义的所有路由（/chat、/documents 等）
    app.include_router(api_module.router)

    # 把 frontend/ 目录挂载到根路径 "/"，充当静态文件服务器（html=True 表示自动返回 index.html）。
    # 注意顺序：必须在 include_router 之后挂载，否则 "/" 会先被静态文件拦截，API 路由失效。
    if FRONTEND_DIR.exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")

    return app


# 模块级实例：uvicorn backend.app:app 启动时找的就是这个变量
app = create_app()

if __name__ == "__main__":
    # 只有直接运行 `python backend/app.py` 时才执行（被 import 时不会执行）
    import uvicorn

    # 默认监听 0.0.0.0:8000，可通过环境变量 HOST / PORT 覆盖
    # （PORT 的默认值原代码写的是整数 8000，而不是字符串 "8000"，运行结果不受影响）
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", 8000)))
