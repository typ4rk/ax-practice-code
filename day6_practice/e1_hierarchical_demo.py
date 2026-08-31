# hierarchical_demo.py - 조회팀과 분석팀을 지휘하는 계층 구조
import re
from dotenv import load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langgraph_supervisor import create_supervisor

load_dotenv()
MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

def llm():
    return ChatBedrockConverse(model=MODEL, region_name="us-east-1", temperature=0)

# 교육용 더미 도구입니다
@tool
def retrieve_docs(query: str) -> str:
    """사내 규정 문서를 검색한다."""
    return f"[문서] {query}: 장비 사외 반출 시 팀장 승인 필수"

@tool
def search_db(target: str) -> str:
    """사내 데이터를 조회한다."""
    return f"[데이터] {target}: 노트북 2대, GPU 서버 1대"

@tool
def analyze(data: str) -> str:
    """데이터를 통계 분석한다."""
    return f"[분석] {data} 결과: 자산 집중도 높음, 분산 배치 권장"

@tool
def write_report(content: str) -> str:
    """마크다운 보고서를 작성한다."""
    return f"# 보고서\n\n{content}"

# 1) 조회팀: 문서 검색과 데이터 조회를 조회팀 Lead가 지휘
research_agent = create_agent(model=llm()
                            , tools=[retrieve_docs]
                            , system_prompt="문서 검색 전담."
                            , name="research_agent")
data_agent = create_agent(model=llm()
                            , tools=[search_db]
                            , system_prompt="사내 데이터 조회 전담."
                            , name="data_agent")
research_team = create_supervisor(
                        [research_agent, data_agent]
                        , model=llm()
                        , prompt="너는 조회팀 Lead다. 문서 검색과 데이터 조회 작업을 분배하라.",
                    ).compile(name="research_team")   # 팀 그래프는 compile 시 name이 필수입니다

# 2) 분석팀: 분석과 보고서를 분석팀 Lead가 지휘
analyst_agent = create_agent(model=llm()
                            , tools=[analyze]
                            , system_prompt="통계 분석 전담."
                            , name="analyst_agent")
report_agent = create_agent(model=llm()
                            , tools=[write_report]
                            , system_prompt="보고서 작성 전담."
                            , name="report_agent")
analysis_team = create_supervisor(
                        [analyst_agent, report_agent]
                        , model=llm()
                        , prompt="너는 분석팀 Lead다. 분석과 보고서 작업을 분배하라.",
                    ).compile(name="analysis_team")

# 3) 최상위: 두 팀을 상위 관리자가 지휘 (팀 그래프를 Agent처럼 넣습니다)
# - 비용(cost) 과다 청구 가능성 (고려 필요)
top = create_supervisor(
                        [research_team, analysis_team],
                        model=llm(),
                        prompt=(
                            # !!! Top supervisor prompt !!! 
                            "너는 회사 전체 Supervisor다.\n"
                            "- 데이터, 문서 조회는 research_team\n"
                            "- 분석, 보고서 작성은 analysis_team\n"
                            "조회가 먼저 필요하면 research_team부터 호출하라."
                        ),
                    ).compile()

if __name__ == "__main__":
    q = "클라우드운영팀 GPU 자산을 조회해서 분석하고 보고서로 만들어줘"
    print(f"질문: {q}\n")
    for event in top.stream(
        {"messages": [HumanMessage(content=q)]},
        stream_mode="updates",
        subgraphs=True,        # 팀 내부 흐름까지 추적합니다
        config={"recursion_limit": 40},
    ):
        path, update = event   # subgraphs=True면 경로와 업데이트 튜플로 옵니다
        for node in update:
            print(f"  {'/'.join(map(str, path)) or 'top'} -> {node}")

# [memo]
# ① top Lead        "조회가 먼저" 판단        → research_team 호출
# ②   조회팀 Lead     "데이터 조회다" 판단      → data_agent 호출
# ③     data_agent    model → tools(search_db) → model
# ④   조회팀 Lead     결과 확인               → top 으로 복귀
# ⑤ top Lead        "이제 분석" 판단          → analysis_team 호출
# ⑥   분석팀 Lead     "분석이다" 판단          → analyst_agent 호출
# ⑦     analyst_agent model                  (도구 실행 없음)
# ⑧   분석팀 Lead     결과 확인               → top 으로 복귀
# ⑨ top Lead        최종 종합
#
# [meaning]
# agent — create_supervisor가 만든 감독자의 LLM 판단 노드
# model — create_agent가 만든 작업자의 LLM 노드
# tools — 도구를 실제로 실행하는 노드
# research_team / data_agent — 부모 그래프에서 본 자식 노드 이름

# [result]
# 질문: 클라우드운영팀 GPU 자산을 조회해서 분석하고 보고서로 만들어줘
#
#   supervisor:d56a615f-f835-bfc7-ce51-8e08e66eb02b -> agent
#   top -> supervisor
#   research_team:6e7106c2-9411-d98f-b99e-c5572dfb3f28/supervisor:0530de7a-654e-c0e5-bdd3-ac8954e7b708 -> agent
#   research_team:6e7106c2-9411-d98f-b99e-c5572dfb3f28 -> supervisor
#   research_team:6e7106c2-9411-d98f-b99e-c5572dfb3f28/data_agent:a5ef364b-d849-fae8-e9e3-186c28be3c1f -> model
#   research_team:6e7106c2-9411-d98f-b99e-c5572dfb3f28/data_agent:a5ef364b-d849-fae8-e9e3-186c28be3c1f -> tools
#   research_team:6e7106c2-9411-d98f-b99e-c5572dfb3f28/data_agent:a5ef364b-d849-fae8-e9e3-186c28be3c1f -> model
#   research_team:6e7106c2-9411-d98f-b99e-c5572dfb3f28 -> data_agent
#   research_team:6e7106c2-9411-d98f-b99e-c5572dfb3f28/supervisor:eac699b9-04d6-b817-0b0a-d70026d9afb4 -> agent
#   research_team:6e7106c2-9411-d98f-b99e-c5572dfb3f28 -> supervisor
#   top -> research_team
#   supervisor:61939e45-82db-946d-0bd0-b912be299db7 -> agent
#   top -> supervisor
#   analysis_team:fefb5570-9920-45d9-777b-a35ddece9cc3/supervisor:ab453bb3-f489-4c2b-fad1-15710b1b7bdd -> agent
#   analysis_team:fefb5570-9920-45d9-777b-a35ddece9cc3 -> supervisor
#   analysis_team:fefb5570-9920-45d9-777b-a35ddece9cc3/analyst_agent:fb2f8e3a-0e6c-8667-a71a-d17008e0cb9f -> model
#   analysis_team:fefb5570-9920-45d9-777b-a35ddece9cc3 -> analyst_agent
#   analysis_team:fefb5570-9920-45d9-777b-a35ddece9cc3/supervisor:d6a074c8-81bb-1aff-c195-2b84f28d58bf -> agent
#   analysis_team:fefb5570-9920-45d9-777b-a35ddece9cc3 -> supervisor
#   top -> analysis_team
#   supervisor:046cdb5d-b7b5-efb0-ebe7-fccd234bceb8 -> agent
#   top -> supervisor