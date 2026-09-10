from __future__ import annotations

from cuad.api.routes import router
from fastapi import FastAPI


def create_app() -> FastAPI:
    app = FastAPI(title="CUAD-STLF API", version="0.2.0")
    app.include_router(router)
    return app


app = create_app()
