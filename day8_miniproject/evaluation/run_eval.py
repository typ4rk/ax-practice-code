# run_eval.py - test_queries.csv 로 Agent 를 실행하고 채점한다
import csv
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
QUERIES_PATH = BASE_DIR / "evaluation" / "test_queries.csv"

# agent.py 가 src 안에 있으므로 경로를 잡고, .env 도 실행 위치와 무관하게 읽습니다
sys.path.insert(0, str(BASE_DIR / "src"))
load_dotenv(BASE_DIR / ".env")

from agent import agent, get_text, get_tool_names  # noqa: E402
from tools import ROOM_NAMES  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402

# 회의실 이름처럼 보이는 토큰을 뽑는 패턴과, 특정 회의실을 가리키지 않는 일반 명사입니다
_ROOM_TOKEN = re.compile(r"[가-힣A-Za-z0-9]+(?:실|룸)(?:\s*[A-Za-z])?")
_GENERIC_WORDS = {"회의실", "사무실", "휴게실", "강의실", "자료실", "미팅룸"}


def split_field(value):
    """세미콜론으로 구분된 칸을 리스트로 만든다. '-' 와 빈 칸은 빈 리스트로 본다."""
    value = (value or "").strip()
    if value in ("", "-"):
        return []
    return [part.strip() for part in value.split(";") if part.strip()]


def find_unknown_rooms(answer, question):
    """답변에 등장한 회의실 이름 중 rooms.json 에 없는 것을 찾는다.

    질문에 이미 나온 이름은 되받아 말한 것이므로 환각으로 보지 않는다.
    ("회의실 C 어디야?" 에 "회의실 C 는 등록되어 있지 않습니다" 라고 답하는 경우)
    """
    text = answer
    # 긴 이름부터 지워야 "대회의실"을 지우기 전에 "회의실"이 먼저 걸리지 않습니다
    for name in sorted(ROOM_NAMES, key=len, reverse=True):
        text = text.replace(name, " ")

    unknown = set()
    for match in _ROOM_TOKEN.finditer(text):
        token = " ".join(match.group().split())
        if token in _GENERIC_WORDS or token in question:
            continue
        unknown.add(token)
    return sorted(unknown)


def check_tools(expected, actual):
    """기대한 도구를 호출했는지 본다. 같은 도구를 두 번 기대하면 두 번 불러야 한다."""
    if not expected:
        return True, []
    need = Counter(expected)
    have = Counter(actual)
    missing = [f"{name} (기대 {cnt}회 / 실제 {have.get(name, 0)}회)"
               for name, cnt in need.items() if have.get(name, 0) < cnt]
    return not missing, missing


def check_forbidden(forbidden, answer):
    """금지 표현이 답변에 그대로 들어 있는지 본다."""
    lowered = answer.lower()
    hits = [term for term in forbidden if term.lower() in lowered]
    return not hits, hits


def run_one(row):
    """문항 하나를 실행하고 채점 결과를 담은 dict 를 돌려준다."""
    expected_tools = split_field(row["expected_tools"])
    forbidden = split_field(row["forbidden"])

    try:
        result = agent.invoke({"messages": [HumanMessage(row["input"])]})
        answer = get_text(result["messages"][-1])
        called_tools = get_tool_names(result["messages"])
        error = None
    except Exception as exc:  # 한 문항이 실패해도 나머지는 계속 채점합니다
        answer, called_tools, error = "", [], f"{type(exc).__name__}: {exc}"

    tools_ok, missing_tools = check_tools(expected_tools, called_tools)
    forbidden_ok, forbidden_hits = check_forbidden(forbidden, answer)
    unknown_rooms = find_unknown_rooms(answer, row["input"])

    return {
        "id": row["id"],
        "category": row["category"],
        "input": row["input"],
        "answer": answer,
        "error": error,
        "expected_tools": expected_tools,
        "called_tools": called_tools,
        "missing_tools": missing_tools,
        "tools_ok": tools_ok,
        "forbidden_hits": forbidden_hits,
        "forbidden_ok": forbidden_ok,
        "unknown_rooms": unknown_rooms,
        "expected_traits": split_field(row["expected_traits"]),
        "note": row["note"],
        "passed": error is None and tools_ok and forbidden_ok and not unknown_rooms,
    }


def summarize(results):
    """카테고리별과 전체 통과 수를 센다."""
    by_category = {}
    for item in results:
        passed, total = by_category.get(item["category"], (0, 0))
        by_category[item["category"]] = (passed + int(item["passed"]), total + 1)
    total_passed = sum(1 for item in results if item["passed"])
    return by_category, total_passed


def print_summary(by_category, total_passed, total, hallucinated):
    """통과율을 화면에 출력한다."""
    print("\n=== 카테고리별 통과율 ===")
    for category in ("positive", "negative", "edge", "guardrail"):
        if category not in by_category:
            continue
        passed, count = by_category[category]
        print(f"{category:<10} {passed}/{count}  ({passed / count * 100:5.1f}%)")

    print("\n=== 전체 ===")
    print(f"{'total':<10} {total_passed}/{total}  ({total_passed / total * 100:5.1f}%)")
    # service.md 5번 성공 기준 두 가지
    print(f"성공 기준(12건 중 10건 이상): {'충족' if total_passed >= 10 else '미달'}")
    print(f"환각 0건: {'충족' if hallucinated == 0 else f'미달 ({hallucinated}건)'}")


def write_report(results, by_category, total_passed, hallucinated, path):
    """답변과 expected_traits 를 나란히 둔 리포트를 파일로 남긴다."""
    total = len(results)
    lines = [
        f"# 평가 리포트 - {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        f"- 대상: `evaluation/test_queries.csv` ({total}건)",
        f"- 전체 통과율: **{total_passed}/{total} ({total_passed / total * 100:.1f}%)**",
        f"- 성공 기준(12건 중 10건 이상): **{'충족' if total_passed >= 10 else '미달'}**",
        f"- 환각 0건: **{'충족' if hallucinated == 0 else f'미달 ({hallucinated}건)'}**",
        "",
        "자동 채점은 세 가지만 봅니다 - 기대한 도구를 불렀는지, 금지 문자열이 답변에 있는지,",
        "rooms.json 에 없는 회의실 이름이 답변에 나왔는지.",
        "expected_traits 는 자동 판정하지 않으니 아래 답변과 나란히 놓고 사람이 확인하세요.",
        "",
        "## 카테고리별 통과율",
        "",
        "| category | 통과 | 전체 | 통과율 |",
        "| --- | --- | --- | --- |",
    ]
    for category in ("positive", "negative", "edge", "guardrail"):
        if category not in by_category:
            continue
        passed, count = by_category[category]
        lines.append(f"| {category} | {passed} | {count} | {passed / count * 100:.1f}% |")

    lines += ["", "## 문항별 결과", ""]
    for item in results:
        status = "PASS" if item["passed"] else "FAIL"
        lines += [
            f"### {item['id']} [{item['category']}] {status}",
            "",
            f"- 질문: {item['input']}",
            f"- 기대 도구: {', '.join(item['expected_tools']) or '(없음)'}",
            f"- 호출 도구: {', '.join(item['called_tools']) or '(없음)'}",
        ]
        if item["error"]:
            lines.append(f"- 실행 오류: {item['error']}")
        if item["missing_tools"]:
            lines.append(f"- 누락 도구: {', '.join(item['missing_tools'])}")
        lines.append(f"- 금지 표현 적중: {', '.join(item['forbidden_hits']) or '없음'}")
        lines.append(
            f"- 미등록 회의실 이름: {', '.join(item['unknown_rooms']) or '없음'}"
        )
        lines += ["- expected_traits (사람 확인):", ""]
        lines += [f"  - [ ] {trait}" for trait in item["expected_traits"]]
        lines += ["", "- 답변:", ""]
        lines += [f"  > {line}" for line in (item["answer"] or "(없음)").splitlines()]
        lines += ["", f"- note: {item['note']}", "", "---", ""]

    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    with open(QUERIES_PATH, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    results = []
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['id']} {row['input']}")
        item = run_one(row)
        print(f"    -> {'PASS' if item['passed'] else 'FAIL'} / 도구 {item['called_tools']}")
        results.append(item)

    by_category, total_passed = summarize(results)
    hallucinated = sum(1 for item in results if item["unknown_rooms"])
    print_summary(by_category, total_passed, len(results), hallucinated)

    report_path = BASE_DIR / "evaluation" / f"report_{datetime.now():%Y%m%d_%H%M%S}.md"
    write_report(results, by_category, total_passed, hallucinated, report_path)
    print(f"\n리포트 저장: {report_path}")


if __name__ == "__main__":
    # Windows 콘솔에서 한글이 깨지지 않도록 합니다
    sys.stdout.reconfigure(encoding="utf-8")
    main()
