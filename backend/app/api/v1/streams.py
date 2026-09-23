"""ZLMediaKit 实时流状态查询接口。

浏览器不能直接访问 ZLMediaKit 的管理接口（存在跨域限制，也会暴露密钥），
因此由业务后端代为查询，只向前端返回必要字段。
"""

import json
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from fastapi import APIRouter

from app.config import settings

router = APIRouter(prefix="/api/v1", tags=["streams"])


def _fetch_media_list() -> dict:
    url = f"{settings.ZLMEDIAKIT_URL}/index/api/getMediaList?secret={settings.ZLMEDIAKIT_SECRET}"
    with urlopen(url, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


@router.get("/streams")
async def list_streams():
    """返回当前 ZLMediaKit 中真实存在的直播流。"""
    try:
        payload = _fetch_media_list()
    except (HTTPError, URLError, TimeoutError, ValueError) as error:
        return {
            "online": False,
            "streams": [],
            "error": f"无法连接 ZLMediaKit: {error}",
        }

    if payload.get("code") != 0:
        return {
            "online": False,
            "streams": [],
            "error": payload.get("msg", "ZLMediaKit 返回错误"),
        }

    # 同一路流在 ZLMediaKit 中会有 rtmp / rtsp / hls / ts / fmp4 等多条记录，
    # 这里按流名去重，并优先保留带完整视频轨信息的那条。
    unique: dict = {}
    for item in payload.get("data") or []:
        stream = item.get("stream")
        if not stream:
            continue
        video_track = next(
            (track for track in (item.get("tracks") or []) if track.get("codec_type") == 0),
            None,
        )
        if stream in unique and unique[stream]["video_codec"]:
            continue
        unique[stream] = {
            "stream": stream,
            "app": item.get("app"),
            "schema": item.get("schema"),
            "video_codec": video_track.get("codec_id_name") if video_track else None,
            "width": video_track.get("width") if video_track else None,
            "height": video_track.get("height") if video_track else None,
            "fps": video_track.get("fps") if video_track else None,
            "readers": item.get("readerCount", 0),
            "alive_seconds": item.get("aliveSecond"),
        }

    return {"online": True, "streams": list(unique.values())}
