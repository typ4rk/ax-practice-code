# mcp_verify.py - 파이썬 MCP 클라이언트로 서버를 직접 검증
import asyncio
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import AnyUrl   # read_resource는 문자열이 아니라 URL 객체를 받습니다

SERVER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d2_mcp_server.py")


async def main():
    # 1) 서버를 자식 프로세스로 띄울 방법을 기술
    #    sys.executable: 현재 파이썬 인터프리터 경로 (python/python3 문제 회피)
    params = StdioServerParameters(command=sys.executable, args=[SERVER_PATH])

    # 2) stdio로 연결하고 세션 시작
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()   # MCP 초기 핸드셰이크

            # 3) 검증 1: 도구 목록 확인
            tools = await session.list_tools()
            print("=== 노출된 도구 목록 ===")
            for t in tools.tools:
                print(f"- {t.name}: {t.description.splitlines()[0]}")

            # 4) 검증 2: 도구 호출
            print("\n=== 도구 호출 검증 ===")
            r1 = await session.call_tool("search_employee", {"name": "김하늘"})
            print(f"search_employee -> {r1.content[0].text}")

            r2 = await session.call_tool("list_team_members", {"team": "클라우드운영팀"})
            print(f"list_team_members -> {r2.content[0].text[:80]}")

            r3 = await session.call_tool("get_asset", {"owner": "김하늘"})
            print(f"get_asset -> {r3.content[0].text}")

            r4 = await session.call_tool("list_projects", {"team": "물류플랫폼팀"})
            print(f"list_projects -> {r4.content[0].text}")

            # 5) 검증 3: 에러 케이스도 확인
            r5 = await session.call_tool("search_employee", {"name": "홍길동"})
            print(f"없는 직원 -> {r5.content[0].text}")

            ##########################################################
            # 6) 검증 4: 리소스 (도구가 "호출"이라면 리소스는 "읽기")
            print("\n=== 리소스 검증 ===")
            # employees://{employee_id} 처럼 {}가 들어간 URI는 '템플릿'이라
            # list_resources()가 아니라 list_resource_templates()에 잡힙니다.
            templates = await session.list_resource_templates()
            for t in templates.resourceTemplates:
                print(f"- (템플릿) {t.uriTemplate}: {t.description}")

            res = await session.read_resource(AnyUrl("employees://1"))
            print(f"employees://1 -> {res.contents[0].text}")

            # 7) 검증 5: 프롬프트 (서버가 제공하는 프롬프트 템플릿)
            print("\n=== 프롬프트 검증 ===")
            prompts = await session.list_prompts()
            for p in prompts.prompts:
                args = ", ".join(a.name for a in p.arguments or [])
                print(f"- {p.name}({args}): {p.description}")

            # asset_report(team: str)은 인자가 필수입니다. 빼면 에러가 납니다.
            got = await session.get_prompt("asset_report", {"team": "클라우드운영팀"})
            for msg in got.messages:
                print(f"[{msg.role}] {msg.content.text}")

            ##########################################################


if __name__ == "__main__":
    asyncio.run(main())

# [result]
# === 노출된 도구 목록 ===
# - search_employee: 삼성SDS 임직원 디렉터리에서 이름으로 직원 정보를 조회한다.
# - list_team_members: 팀 이름으로 소속 임직원 목록을 조회한다.
# - get_asset: 사내 자산(노트북, 모니터 등)을 조회한다.
# - list_projects: 진행 중인 프로젝트 목록을 조회한다.

# === 도구 호출 검증 ===
# search_employee -> {"id": 1, "name": "김하늘", "team": "클라우드운영팀", "role": "팀장", "email": "haneul.kim@samsungsds.example.com"}
# list_team_members -> {
#   "count": 3,
#   "members": [
#     {
#       "id": 1,
#       "name": "김하늘",
#       "
# get_asset -> {
#   "count": 2,
#   "assets": [
#     {
#       "asset_id": "A-1001",
#       "type": "노트북",
#       "model": "갤럭시북4 프로",
#       "owner": "김하늘",
#       "status": "사용중"
#     },
#     {
#       "asset_id": "A-1006",
#       "type": "모니터",
#       "model": "뷰피니티 S8",
#       "owner": "김하늘",
#       "status": "사용중"
#     }
#   ]
# }
# list_projects -> [
#   {
#     "project_id": "P-2601",
#     "name": "차세대 물류 플랫폼 구축",
#     "team": "물류플랫폼팀",
#     "status": "진행중",
#     "member_count": 12
#   },
#   {
#     "project_id": "P-2603",
#     "name": "물류 관제 대시보드 고도화",
#     "team": "물류플랫폼팀",
#     "status": "진행중",
#     "member_count": 5
#   }
# ]
# 없는 직원 -> '홍길동' 직원을 찾을 수 없습니다. 등록된 직원: 김하늘, 박도윤, 이서준, 최민준, 정하은
#
#####################################################
# === 리소스 검증 ===
# - (템플릿) employees://{employee_id}: 직원 상세 정보를 URI로 제공한다. 예: employees://1
# employees://1 -> {"id": 1, "name": "김하늘", "team": "클라우드운영팀", "role": "팀장", "email": "haneul.kim@samsungsds.example.com"}

# === 프롬프트 검증 ===
# - asset_report(team): 팀별 자산 현황 보고서 작성용 프롬프트.
# [user] 클라우드운영팀의 자산 현황을 조사해 보고서를 작성하세요.
# 1. search_employee로 팀원을 확인하고
# 2. get_asset으로 팀원별 자산을 조회하고
# 3. 유형별 수량을 표로 정리하고 재고 자산이 있으면 배정 제안을 덧붙이세요.
#####################################################