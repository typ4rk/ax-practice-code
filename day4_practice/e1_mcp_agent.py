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
    result = await agent.ainvoke(
        {"messages": [("user", "김하늘 님이 무슨 자산을 갖고 있는지 알려주세요.")]}
        # -> 사용한 도구 1개: get_asset({'owner': '김하늘'})
        #{"messages": [("user", "김하늘 님이 무슨 자산을 갖고 있는지 알려주세요. 1000000*300 값은?")]}
        # -> 사용한 도구 2개: get_asset({'owner': '김하늘'}) -> calculator({'expression': '1000000*300'})
        #{"messages": [("user", "김하늘 님이 무슨 자산을 갖고 있는지 알려주세요. 김하늘 님이 소속된 팀에서 하는 프로젝트 목록을 알려줘. ")]}
        # -> 사용한 도구 3개: search_employee({'name': '김하늘'}) -> get_asset({'owner': '김하늘'}) -> list_projects({'team': '클라우드운영팀'})        
    )

    print(f"\n답변: {get_text(result['messages'][-1])}")


    # 테스트: 어떤 도구를 어떤 인자로 썼는지 순서대로 모읍니다 (AIMessage.tool_calls에 기록됩니다)
    used = []
    for m in result["messages"]:                          
        for tc in getattr(m, "tool_calls", None) or []:   
            used.append(f"{tc['name']}({tc['args']})")    
    
    print(f"\n사용한 도구 {len(used)}개: {' -> '.join(used)}")

if __name__ == "__main__":
    asyncio.run(main())

# [result]
# MCP 도구 4개: ['search_employee', 'list_team_members', 'get_asset', 'list_projects']
#
# 답변: 김하늘 님은 현재 **2개**의 자산을 보유하고 있습니다:
#
# 1. **노트북** (자산번호: A-1001)
#    - 모델: 갤럭시북4 프로
#    - 상태: 사용중
#
# 2. **모니터** (자산번호: A-1006)
#    - 모델: 뷰피니티 S8
#    - 상태: 사용중