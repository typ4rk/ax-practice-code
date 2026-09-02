# tools.py - 회의실 안내 도메인 도구
import json
from pathlib import Path

from langchain_core.tools import tool

_ROOMS_PATH = Path(__file__).resolve().parent.parent / "data" / "rooms.json"


def _load_rooms():
    """회의실 목록 JSON 을 읽어 리스트로 돌려준다."""
    # Windows 기본 인코딩(cp949)으로 열면 한글 회의실 이름에서 깨지므로 utf-8 을 명시합니다
    with open(_ROOMS_PATH, encoding="utf-8") as f:
        return json.load(f)


# 더미 데이터라 모듈을 읽을 때 한 번만 불러 둡니다
_ROOMS = _load_rooms()
# 채점 스크립트에서도 등록된 이름 목록이 필요해 공개합니다
ROOM_NAMES = [room["name"] for room in _ROOMS]


def _to_json(value):
    """도구 반환값을 한글이 깨지지 않는 JSON 문자열로 만든다."""
    return json.dumps(value, ensure_ascii=False)


@tool
def find_rooms_by_capacity(people: int) -> str:
    """요청한 인원이 들어갈 수 있는 회의실을 모두 찾는다.

    "8명 회의실 있어?", "12명 들어가는 방 알려줘" 처럼 인원 조건이 나올 때 쓴다.
    특정 회의실의 층이나 장비를 묻는 질문에는 이 도구 대신 get_room_detail 을 쓴다.
    수용 인원이 요청 인원 이상인 회의실을 작은 방부터 순서대로 돌려준다.
    조건에 맞는 방이 없으면 error 와 등록된 회의실 이름 전체가 돌아오며,
    그때는 회의실을 지어내지 말고 그 목록을 그대로 안내한다.

    Args:
        people: 회의 참석 인원 수

    Returns:
        JSON 문자열. [{"name", "floor", "capacity", "equipment"}, ...]
    """
    matched = [room for room in _ROOMS if room["capacity"] >= people]
    if not matched:
        return _to_json(
            {
                "error": "no_match",
                "requested": people,
                "max_capacity": max(room["capacity"] for room in _ROOMS),
                "rooms": ROOM_NAMES,
            }
        )
    return _to_json(sorted(matched, key=lambda room: room["capacity"]))


@tool
def get_room_detail(name: str) -> str:
    """회의실 이름으로 층·수용 인원·장비를 조회한다.

    "회의실 B는 몇 층이야?", "세미나실에 프로젝터 있어?" 처럼
    회의실 이름이 질문에 나올 때 쓴다.
    인원 조건만 있고 이름이 없으면 find_rooms_by_capacity 를 쓴다.
    이름은 정확히 일치해야 하며, 등록되지 않은 이름이면 error 와 함께
    등록된 회의실 이름 전체가 돌아온다. 그때는 정보를 지어내지 말고
    등록되지 않았다고 답한 뒤 그 목록을 안내한다.

    Args:
        name: 회의실 이름 (예: "회의실 B", "대회의실")

    Returns:
        JSON 문자열. {"name", "floor", "capacity", "equipment"}
    """
    # 비슷한 이름을 임의로 골라 주면 없는 회의실을 안내하게 되므로 정확히 일치할 때만 돌려줍니다
    wanted = name.strip()
    for room in _ROOMS:
        if room["name"] == wanted:
            return _to_json(room)
    return _to_json({"error": "not_found", "requested": wanted, "available": ROOM_NAMES})


TOOLS = [find_rooms_by_capacity, get_room_detail]
