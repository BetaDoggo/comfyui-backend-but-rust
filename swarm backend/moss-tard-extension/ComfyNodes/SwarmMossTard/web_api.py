"""HTTP routes for live fuzzy `@` and `by ` artist autocomplete in ComfyUI-MossTard."""
from __future__ import annotations

from pathlib import Path

from .mosstard_core.engram_store import ENGRAM_CACHE
from .nodes import get_active_table_path, list_engram_sources, resolve_engram_path

SEARCH_ROUTE = "/mosstard/search"
INFO_ROUTE = "/mosstard/info"


def _resolve_index(file_param: str):
    candidates = []
    if file_param and not file_param.startswith("("):
        candidates.append(file_param)
    active = get_active_table_path()
    if active:
        candidates.append(active)
    candidates.extend(list_engram_sources())
    for c in candidates:
        p = resolve_engram_path(c)
        if p is not None and p.is_file():
            try:
                return ENGRAM_CACHE.get_index_only(p)
            except Exception:
                continue
    return None


def search_payload(file_param: str, query: str, limit: int = 20) -> dict:
    try:
        idx = _resolve_index(file_param)
    except Exception as exc:
        return {"items": [], "total": 0, "error": str(exc)}
    if idx is None:
        return {"items": [], "total": 0, "error": "No MOSS-TARD checkpoint or table found"}
    return {
        "items": idx.search(query, limit=limit, min_score=0.32),
        "total": len(idx.names),
        "vocab_file": Path(idx.source_path).name,
    }


def info_payload(file_param: str) -> dict:
    try:
        idx = _resolve_index(file_param)
    except Exception as exc:
        return {"found": False, "total": 0, "error": str(exc)}
    if idx is None:
        return {"found": False, "total": 0, "files": list_engram_sources()}
    return {
        "found": True,
        "total": len(idx.names),
        "vocab_file": Path(idx.source_path).name,
        "sha256": idx.sha256[:12],
        "files": list_engram_sources(),
    }


def register() -> None:
    from aiohttp import web
    from server import PromptServer

    routes = PromptServer.instance.routes

    @routes.get(SEARCH_ROUTE)
    async def _handle_search(request):
        file_param = request.query.get("file", "")
        query = request.query.get("q", "")
        try:
            limit = int(request.query.get("limit", "20"))
        except ValueError:
            limit = 20
        return web.json_response(search_payload(file_param, query, limit=limit))

    @routes.get(INFO_ROUTE)
    async def _handle_info(request):
        file_param = request.query.get("file", "")
        return web.json_response(info_payload(file_param))
