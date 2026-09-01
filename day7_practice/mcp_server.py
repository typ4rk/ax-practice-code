# mcp_server.py - 삼성SDS 교육용 더미 사내 데이터 MCP 서버 (fastmcp)
"""노출하는 도구 4개:
  - search_employee(name)      임직원 개인 조회
  - list_team_members(team)    팀별 임직원 목록
  - get_asset(owner)           자산 조회
  - list_projects(team)        프로젝트 목록

실행: python mcp_server.py
(stdio 모드로 대기합니다. 단독으로 쓰는 파일이 아니라
 클라이언트가 자식 프로세스로 띄워서 사용합니다)
"""
import json
import os
from fastmcp import FastMCP

mcp = FastMCP("sds-company-data")

# make_data.py가 만든 JSON 3개를 코드와 같은 폴더에서 로드합니다 (교육용 더미 데이터)
BASE = os.path.dirname(os.path.abspath(__file__))
EMPLOYEES = json.load(open(os.path.join(BASE, "employees.json"), encoding="utf-8"))
ASSETS = json.load(open(os.path.join(BASE, "assets.json"), encoding="utf-8"))
PROJECTS = json.load(open(os.path.join(BASE, "projects.json"), encoding="utf-8"))


@mcp.tool()
def search_employee(name: str) -> str:
    """삼성SDS 임직원 디렉터리에서 이름으로 직원 정보를 조회한다.

    직원의 소속 팀, 직무, 이메일이 필요할 때 사용한다.
    팀 전체 명단이나 인원수에는 사용하지 않는다 (list_team_members 사용).
    자산이나 프로젝트 질문에도 사용하지 않는다 (get_asset, list_projects 사용).

    Args:
        name: 직원의 정확한 한국어 이름
    """
    for emp in EMPLOYEES:
        if emp["name"] == name:
            return json.dumps(emp, ensure_ascii=False)
    names = ", ".join(e["name"] for e in EMPLOYEES)
    return f"'{name}' 직원을 찾을 수 없습니다. 등록된 직원: {names}"


@mcp.tool()
def list_team_members(team: str) -> str:
    """팀 이름으로 소속 임직원 목록을 조회한다.

    특정 팀의 인원수나 명단이 필요할 때 사용한다.
    개별 직원의 상세 정보는 search_employee를 사용한다.

    Args:
        team: 팀 이름 (예: '클라우드운영팀', '물류플랫폼팀')
    """
    rows = [e for e in EMPLOYEES if e["team"] == team]
    if not rows:
        teams = sorted({e["team"] for e in EMPLOYEES})
        return f"'{team}' 팀을 찾을 수 없습니다. 등록된 팀: {teams}"
    return json.dumps({"count": len(rows), "members": rows}, ensure_ascii=False, indent=2)


@mcp.tool()
def get_asset(owner: str = "") -> str:
    """사내 자산(노트북, 모니터 등)을 조회한다.

    Args:
        owner: 사용자 이름으로 필터. 빈 문자열이면 전체 자산 반환
    """
    rows = [a for a in ASSETS if not owner or a["owner"] == owner]
    if not rows:
        return f"'{owner}' 사용자의 자산이 없습니다."
    return json.dumps({"count": len(rows), "assets": rows}, ensure_ascii=False, indent=2)


@mcp.tool()
def list_projects(team: str = "") -> str:
    """진행 중인 프로젝트 목록을 조회한다.

    Args:
        team: 팀 이름으로 필터 (예: '물류플랫폼팀'). 빈 문자열이면 전체
    """
    rows = [p for p in PROJECTS if not team or p["team"] == team]
    if not rows:
        return f"'{team}' 팀의 프로젝트가 없습니다."
    return json.dumps(rows, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run()   # stdio 모드로 실행

# [result]
# 질문: 출장 규정에서 식비와 숙박비 근거를 찾고, 물류플랫폼팀 임직원 수와 진행 중인 프로젝트를 조회해서, 다음 분기 출장 예산 검토 보고를 종합해줘
#
# [supervisor] 출장 규정에서 식비와 숙박비 근거를 찾고, 물류플랫폼팀 임직원 수와 진행 중인 프로젝트를 조회해서, 다음 분기 출장 예산 검토 보고를 종합해줘
# [supervisor] 도구: transfer_to_research_agent({})
# [transfer_to_research_agent] Successfully transferred to research_agent
# [research_agent] 출장 규정 관련 문서를 찾을 수 없습니다. 또한 물류플랫폼팀의 임직원 수와 진행 중인 프로젝트 정보는 제가 담당하는 사내 규정 문서 검색 범위가 아닙니다.
#
# **검색 결과:**
# - 출장 식비 및 숙박비 규정: 관련 문서를 찾지 못했습니다.
# - 물류플랫폼팀 임직원 수 및 프로젝트 정보: 담당 범위가 아닙니다.
#
# 따라서 다음 분기 출장 예산 검토 보고서를 작성
# [research_agent] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] 출장 규정에서 식비와 숙박비 근거를 찾고, 물류플랫폼팀 임직원 수와 진행 중인 프로젝트를 조회해서, 다음 분기 출장 예산 검토 보고를 종합해줘
# [supervisor] 도구: transfer_to_research_agent({})
# [transfer_to_research_agent] Successfully transferred to research_agent
# [research_agent] 출장 규정 관련 문서를 찾을 수 없습니다. 또한 물류플랫폼팀의 임직원 수와 진행 중인 프로젝트 정보는 제가 담당하는 사내 규정 문서 검색 범위가 아닙니다.
#
# **검색 결과:**
# - 출장 식비 및 숙박비 규정: 관련 문서를 찾지 못했습니다.
# - 물류플랫폼팀 임직원 수 및 프로젝트 정보: 담당 범위가 아닙니다.
#
# 따라서 다음 분기 출장 예산 검토 보고서를 작성
# [supervisor] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] 도구: transfer_to_data_agent({})
# [transfer_to_data_agent] Successfully transferred to data_agent
# [data_agent] 물류플랫폼팀은 현재 2명의 임직원(박도윤 백엔드, 최민준 프론트엔드)이 소속되어 있으며, 진행 중인 프로젝트는 2건으로 '차세대 물류 플랫폼 구축'(12명 참여)과 '물류 관제 대시보드 고도화'(5명 참여)가 있습니다. 다만 출장 규정의 식비 및 숙박비 근거는 사내 규정 문서에서 찾지 못했으므로, 다음 분기 출장 예산 검토를 위해서는 인사팀이나 경영지원팀에
# [data_agent] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] 출장 규정에서 식비와 숙박비 근거를 찾고, 물류플랫폼팀 임직원 수와 진행 중인 프로젝트를 조회해서, 다음 분기 출장 예산 검토 보고를 종합해줘
# [supervisor] 도구: transfer_to_research_agent({})
# [transfer_to_research_agent] Successfully transferred to research_agent
# [research_agent] 출장 규정 관련 문서를 찾을 수 없습니다. 또한 물류플랫폼팀의 임직원 수와 진행 중인 프로젝트 정보는 제가 담당하는 사내 규정 문서 검색 범위가 아닙니다.
#
# **검색 결과:**
# - 출장 식비 및 숙박비 규정: 관련 문서를 찾지 못했습니다.
# - 물류플랫폼팀 임직원 수 및 프로젝트 정보: 담당 범위가 아닙니다.
#
# 따라서 다음 분기 출장 예산 검토 보고서를 작성
# [supervisor] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] 도구: transfer_to_data_agent({})
# [transfer_to_data_agent] Successfully transferred to data_agent
# [data_agent] 물류플랫폼팀은 현재 2명의 임직원(박도윤 백엔드, 최민준 프론트엔드)이 소속되어 있으며, 진행 중인 프로젝트는 2건으로 '차세대 물류 플랫폼 구축'(12명 참여)과 '물류 관제 대시보드 고도화'(5명 참여)가 있습니다. 다만 출장 규정의 식비 및 숙박비 근거는 사내 규정 문서에서 찾지 못했으므로, 다음 분기 출장 예산 검토를 위해서는 인사팀이나 경영지원팀에
# [supervisor] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] ## 📋 다음 분기 출장 예산 검토 보고서
#
# ### 1. 출장 규정 근거 (식비/숙박비)
# **[검색 결과]**
# - ❌ 출장 식비 규정: 문서 미확인
# - ❌ 출장 숙박비 규정: 문서 미확인
#
# **→ 인사팀 또는 경영지원팀에 별도 확인 필요**
#
# ---
#
# ### 2. 물류플랫폼팀 현황
#
# #### 📊 임직원 현황
# - **총 인원**: 2명
#   - 박도윤 (백엔드