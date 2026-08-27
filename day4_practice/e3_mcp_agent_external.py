# mcp_agent_external.py - 우리 서버 + 공개 MCP 서버를 한 Agent에 붙이기 (심화 과제)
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

# 공개 서버는 여기 한 항목만 바꿔 끼웁니다. 셋 중 하나를 고르거나 직접 찾은 서버를 넣습니다.
#   time  : python -m pip install mcp-server-time      -> ["-m", "mcp_server_time", "--local-timezone", "Asia/Seoul"]
#   ddg   : python -m pip install duckduckgo-mcp-server -> ["-m", "duckduckgo_mcp_server.server"]
#   fetch : python -m pip install mcp-server-fetch      -> ["-m", "mcp_server_fetch"]
EXTERNAL = {
    "command": sys.executable,
    "args": ["-m", "mcp_server_time", "--local-timezone", "Asia/Seoul"],
    "transport": "stdio",
}

# SYSTEM_PROMPT = """당신은 삼성SDS 사내 어시스턴트입니다. 교육용 더미 데이터를 조회해 답합니다.

# [도구 사용 규칙]
# - 임직원 개인 정보 -> search_employee
# - 팀 인원수, 팀 명단 -> list_team_members
# - 자산 현황 -> get_asset
# - 프로젝트 현황 -> list_projects
# - 수치 계산 -> calculator (암산하지 말고 반드시 도구 사용)

# 도구에서 에러 메시지가 오면 그 지침을 따라 수정해서 다시 시도하세요.
# 도구 결과에 근거해서만 답하세요."""
SYSTEM_PROMPT = """당신은 삼성SDS 사내 어시스턴트입니다. 교육용 더미 데이터를 조회해 답합니다.
사내 데이터(임직원, 팀, 자산, 프로젝트)는 sds-company-data 서버의 도구를, 그 밖의 정보는 다른 서버의 도구를 씁니다.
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
        "external": EXTERNAL,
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

    # 두 서버의 도구를 모두 써야 답할 수 있는 질문으로 바꿔 봅니다
    question = "지금 서울 시각을 알려주고, 클라우드운영팀 인원도 함께 알려주세요."
    async for event in agent.astream({"messages": [("user", question)]}, stream_mode="updates"):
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
# MCP 도구 6개: ['search_employee', 'list_team_members', 'get_asset', 'list_projects', 'get_current_time', 'convert_time']
# C:\source\sds-ax-practice-code\day4_practice\e3_mcp_agent_external.py:83: LangGraphDeprecatedSinceV10: create_react_agent has been moved to `langchain.agents`. Please update your import to `from langchain.agents import create_agent`. Deprecated in LangGraph V1.0 to be removed in V2.0.
#   agent = create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)
#   도구 호출: get_current_time({'timezone': 'Asia/Seoul'})
#   도구 호출: list_team_members({'team': '클라우드운영팀'})
#   도구 결과: [get_current_time] {
#   "timezone": "Asia/Seoul",
#   "datetime": "2026-08-27T17:07:07+09:00",
#   "day_
#   도구 결과: [list_team_members] {
#   "count": 3,
#   "members": [
#     {
#       "id": 1,
#       "name": "김하늘",
#       "
#   답변: 현재 **서울 시각**은 **2026년 8월 27일 (목) 오후 5시 7분**입니다.
#
# **클라우드운영팀 인원** 정보입니다:
# - **총 인원**: 3명
# - **팀원 명단**:
#   1. **김하늘** - 팀장 (haneul.kim@samsungsds.example.com)
#   2. **이서준** - 인프라 엔지니어 (seojun.lee@samsungsds.