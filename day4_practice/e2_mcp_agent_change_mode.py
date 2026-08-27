# mcp_agent.py - MCP 서버 + 일반 도구를 함께 쓰는 LangGraph 통합 Agent
import asyncio
import os
import sys
from dotenv import load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent

load_dotenv()


def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


SERVER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d2_mcp_server.py")

SYSTEM_PROMPT = """당신은 삼성SDS 사내 어시스턴트입니다. 교육용 더미 데이터를 조회해 답합니다.

[도구 사용 규칙]
- 임직원 개인 정보 -> search_employee
- 팀 인원수, 팀 명단 -> list_team_members
- 자산 현황 -> get_asset
- 프로젝트 현황 -> list_projects
- 수치 계산 -> calculator (암산하지 말고 반드시 도구 사용)

도구에서 에러 메시지가 오면 그 지침을 따라 수정해서 다시 시도하세요.
도구 결과에 근거해서만 답하세요."""


# MCP 도구와 섞어 쓸 일반 도구
@tool
def calculator(expression: str) -> str:
    """수학 계산을 정확하게 수행한다. 예: '3 * 2000000'"""
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"에러: 계산식이 잘못되었습니다 ({e}). 올바른 수식으로 다시 호출하세요."


async def main():
    # 1) MCP 클라이언트 설정: 서버 이름 -> 실행 방법
    client = MultiServerMCPClient({
        "sds-company-data": {
            "command": sys.executable,
            "args": [SERVER_PATH],
            "transport": "stdio",
        },
        # 서버를 더 붙이고 싶으면 여기에 항목 추가
    })

    # 2) MCP 도구를 LangChain Tool로 변환해 가져오기 (await 필수)
    mcp_tools = await client.get_tools()
    print(f"MCP 도구 {len(mcp_tools)}개: {[t.name for t in mcp_tools]}")

    # 3) 일반 도구와 합치기: 여기부터는 MCP 여부 구분이 사라집니다
    tools = mcp_tools + [calculator]

    # 4) 2-2에서 손으로 조립한 ReAct 구조를 한 줄로
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-east-1",
    )
    agent = create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)

    # 5) 실행: MCP 도구가 섞여 있으므로 비동기 호출(ainvoke) 사용
    # result = await agent.ainvoke(
    #     {"messages": [("user", "김하늘 님이 무슨 자산을 갖고 있는지 알려주세요.")]}
    # )
    #
    #print(f"\n답변: {get_text(result['messages'][-1])}")

    # 5) 변형: 단일 도구 질문과 복합 질문을 섞어 검증 (astream 사용)
    queries = [
        # 단일 MCP 도구
        "박도윤 님의 이메일 주소를 알려주세요.",
        # 팀 단위 조회 (list_team_members)
        "클라우드운영팀 인원이 몇 명인지 알려주세요.",
        # MCP 도구 두 개를 이어야 하는 질문
        "이서준 님이 소속된 팀에서 진행 중인 프로젝트를 알려주세요.",
        # MCP 조회 + 일반 계산 도구를 엮는 복합 질문
        "노트북 자산이 총 몇 대인지 세고 한 대당 200만원이면 총액이 얼마인지 계산해 주세요.",
    ]

    for q in queries:
        print(f"\n{'=' * 60}\n질문: {q}\n{'=' * 60}")
        # astream 함수 호출 (순차적 화면 표시)!!
        async for event in agent.astream(
            {"messages": [("user", q)]},
            stream_mode="updates",
        ):
            for node, update in event.items():
                for m in update.get("messages", []):
                    if getattr(m, "tool_calls", None):
                        for tc in m.tool_calls:
                            print(f"  도구 호출: {tc['name']}({tc['args']})")
                    elif m.type == "tool":
                        print(f"  도구 결과: [{m.name}] {get_text(m)[:80]}")
                    elif m.content:
                        print(f"  답변: {get_text(m)[:200]}")

if __name__ == "__main__":
    asyncio.run(main())

# [result]
# MCP 도구 4개: ['search_employee', 'list_team_members', 'get_asset', 'list_projects']
# ============================================================
# 질문: 박도윤 님의 이메일 주소를 알려주세요.
# ============================================================
#   도구 호출: search_employee({'name': '박도윤'})
#   도구 결과: [search_employee] {"id": 2, "name": "박도윤", "team": "물류플랫폼팀", "role": "백엔드", "email": "doyun.park@s
#   답변: 박도윤 님의 이메일 주소는 **doyun.park@samsungsds.example.com** 입니다.
#
# ============================================================
# 질문: 클라우드운영팀 인원이 몇 명인지 알려주세요.
# ============================================================
#   도구 호출: list_team_members({'team': '클라우드운영팀'})
#   도구 결과: [list_team_members] {
#   "count": 3,
#   "members": [
#     {
#       "id": 1,
#       "name": "김하늘",
#       "
#   답변: 클라우드운영팀 인원은 **총 3명**입니다.
#
# 구성원은 다음과 같습니다:
# 1. **김하늘** - 팀장
# 2. **이서준** - 인프라 엔지니어
# 3. **정하은** - 데이터 분석가
#
# ============================================================
# 질문: 이서준 님이 소속된 팀에서 진행 중인 프로젝트를 알려주세요.
# ============================================================
#   도구 호출: search_employee({'name': '이서준'})
#   도구 결과: [search_employee] {"id": 3, "name": "이서준", "team": "클라우드운영팀", "role": "인프라 엔지니어", "email": "seojun
#   도구 호출: list_projects({'team': '클라우드운영팀'})
#   도구 결과: [list_projects] [
#   {
#     "project_id": "P-2602",
#     "name": "클라우드 비용 최적화",
#     "team": "클라우드운영
#   답변: 이서준 님은 **클라우드운영팀**에 소속되어 있으며, 해당 팀에서 진행 중인 프로젝트는 다음과 같습니다:
#
# 1. **클라우드 비용 최적화** (P-2602)
#    - 상태: 진행중
#    - 참여 인원: 7명
#
# 2. **사내 AI 어시스턴트 도입** (P-2604)
#    - 상태: 진행중
#    - 참여 인원: 4명
#
# 총 2개의 프로젝트가 진행 중입니다.
#
# ============================================================
# 질문: 노트북 자산이 총 몇 대인지 세고 한 대당 200만원이면 총액이 얼마인지 계산해 주세요.
# ============================================================
#   도구 호출: get_asset({'owner': ''})
#   도구 결과: [get_asset] {
#   "count": 8,
#   "assets": [
#     {
#       "asset_id": "A-1001",
#       "type": "노
#   도구 호출: calculator({'expression': '5 * 2000000'})
#   도구 결과: [calculator] 10000000
#   답변: **노트북 자산 현황:**
# - 총 노트북 대수: **5대**
#   - 갤럭시북4 프로: 3대 (김하늘, 박도윤, 최민준)
#   - 갤럭시북4: 2대 (이서준, 재고 1대)
#
# - 한 대당 200만원 기준 총액: **10,000,000원 (1천만원)**