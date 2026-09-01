"""plan_and_execute.py - Plan-and-Execute 완성본 (checkpoint 배포)"""
from typing import TypedDict, Annotated, Literal
from operator import add

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_aws import ChatBedrockConverse
from langgraph.graph import StateGraph, START, END

load_dotenv()

llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region_name="us-east-1",
    temperature=0,
)


def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content

# 한 줄 정리
# 내가 채우는 것은 TypedDict, LLM이 채우는 것은 BaseModel.
# 경계에서 들어오는 데이터만 검증한다는 원칙입니다. 접근 방식도 그에 따라 갈립니다 — state["plan"](딕셔너리)과 plan.steps(속성).

# ---------- 1) State ----------
class State(TypedDict):
    user_request: str
    plan: list[str]
    past_steps: Annotated[list[tuple[str, str]], add]
    final_response: str

# TypedDict를 쓰는 이유
# 1. 노드가 일부 키만 반환합니다.
# - execute_step 함수는 plan과 past_steps만 돌려줍니다. user_request나 final_response는 건드리지 않습니다.
# - BaseModel이면 매 노드마다 모든 필드를 다 채워야 합니다. 부분 갱신이 자연스러운 그래프 상태에는 맞지 않습니다.
# 2. 리듀서를 애노테이션에 붙입니다.
# - past_steps: Annotated[list[tuple[str, str]], add]
#   . LangGraph가 이 애노테이션을 읽어 "이 키는 덮어쓰지 말고 add로 누적하라"를 알아냅니다. 
# - plan은 리듀서가 없어 69행처럼 통째로 덮어쓰기 됩니다. (수행된 plan 은 삭제됨)

# ---------- 2) 계획 수립 노드 ----------
class Plan(BaseModel):
    steps: list[str] = Field(description="순서대로 실행할 단계 리스트")

# BaseModel을 쓰는 이유
# 1. 스키마가 모델에게 전달됩니다. 
#   with_structured_output(Replan)이 이 클래스를 JSON 스키마로 바꿔 넘깁니다.
#   => "action": {
#        "description": "continue=남은 계획 유지, revise=계획 수정, finish=종료",
#        "enum": ["continue", "revise", "finish"]
#      }
# Field(description=...)가 모델이 읽는 설명문이 되고, Literal이 enum이 됩니다. 
# - 앞서 b1_router_only.py에서 본 그 구조입니다. 
# - TypedDict로는 이 설명을 실을 자리가 없습니다.
# 2. 모델 응답을 파싱하는 즉시 검증합니다.

planner_llm = llm.with_structured_output(Plan)


def make_plan(state: State) -> dict:
    plan = planner_llm.invoke(
        f"다음 요청을 5-7단계의 구체적 계획으로 분해하세요.\n"
        f"각 단계는 한 문장, 실행 가능한 행동이어야 합니다.\n\n"
        f"요청: {state['user_request']}"
    )
    print(f"[planner] 계획 {len(plan.steps)}단계")
    for i, s in enumerate(plan.steps):
        print(f"  {i + 1}. {s}")
    return {"plan": plan.steps}


# ---------- 3) 단계 실행 노드 ----------
def execute_step(state: State) -> dict:
    current = state["plan"][0]
    print(f"\n[execute] {current}")

    context = (
        "전체 계획:\n"
        + "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(state["plan"]))
        + "\n\n완료된 단계:\n"
        + "\n".join(f"  - {s}: {r[:60]}" for s, r in state["past_steps"])
        + f"\n\n지금 실행할 단계: {current}\n실행 결과를 한두 문장으로 요약하세요."
    )
    result = get_text(llm.invoke(context))
    return {
        "plan": state["plan"][1:],           # 첫 단계 제거 (덮어쓰기)
        "past_steps": [(current, result)],   # add 리듀서가 누적
    }


# ---------- 4) 재계획 노드 ----------
class Replan(BaseModel):
    """계획을 계속할지, 수정할지, 끝낼지 결정한다."""
    action: Literal["continue", "revise", "finish"] = Field(
        description="continue=남은 계획 유지, revise=계획 수정, finish=종료"
    )
    revised_plan: list[str] = Field(
        default_factory=list, description="revise일 때 새 남은 계획"
    )
    reason: str = Field(description="판단 근거 한 문장")

replanner_llm = llm.with_structured_output(Replan)

def replan(state: State) -> dict:
    decision = replanner_llm.invoke(
        f"원래 요청: {state['user_request']}\n\n"
        f"완료된 단계와 결과:\n"
        + "\n".join(f"  - {s}: {r[:80]}" for s, r in state["past_steps"])
        + "\n\n남은 계획:\n"
        + "\n".join(f"  - {s}" for s in state["plan"])
        + "\n\n판단하세요.\n"
          "- 남은 계획이 여전히 유효하면 continue\n"
          "- 직전 결과 때문에 남은 계획을 바꿔야 하면 revise (새 계획 제시)\n"
          "- 요청에 답하기 충분한 정보가 모였거나 남은 계획이 없으면 finish"
          # 장황한 planning 회피하려면, replan 프롬프트에 아래 한 줄을 추가합니다
          #"- 완료된 단계가 3개를 넘고 핵심 질문에 답할 수 있으면 반드시 finish\n"
          # 또는, main 함수에서 invoke 시 {"recursion_limit": 40} 를 안전장치로 둠
    )
    print(f"[replan] {decision.action} - {decision.reason}")
    if decision.action == "revise":
        return {"plan": decision.revised_plan}
    if decision.action == "finish":
        return {"plan": []}
    return {}

    # LLM의 결정은 plan을 어떻게 바꾸느냐로만 반영됩니다.
    #
    # 결정	     replan이 반환	     결과
    #-------------------------------------------------
    # continue	{}	                plan 그대로 → 계속
    # revise	{"plan": 새 계획}	 새 계획으로 교체
    # finish	{"plan": []}	    plan을 비워서 종료 유도

def after_replan(state: State) -> Literal["execute", "finalize"]:
    return "finalize" if not state["plan"] else "execute"


# ---------- 5) 마무리 노드 ----------
def finalize(state: State) -> dict:
    summary = "\n".join(f"- {s}: {r[:100]}" for s, r in state["past_steps"])
    response = llm.invoke(
        f"원래 요청: {state['user_request']}\n\n실행 내역:\n{summary}\n\n"
        f"실행 내역을 근거로 최종 답변을 작성하세요."
    )
    return {"final_response": get_text(response)}


# ---------- 6) 그래프 조립 ----------
builder = StateGraph(State)
builder.add_node("planner", make_plan)
builder.add_node("execute", execute_step)
builder.add_node("replan", replan)
builder.add_node("finalize", finalize)

builder.add_edge(START, "planner")
builder.add_edge("planner", "execute")
builder.add_edge("execute", "replan")
builder.add_conditional_edges("replan", after_replan,
                              {"execute": "execute", "finalize": "finalize"})
builder.add_edge("finalize", END)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke(
        {
            # 교육용 더미 데이터 기반 시나리오입니다
            "user_request": "클라우드운영팀의 이번 분기 클라우드 비용을 분석해서 다음 분기 예산을 추정",
            "plan": [],
            "past_steps": [],
            "final_response": "",
        },
        {"recursion_limit": 40},   # 안전장치: 무한 반복 방지
    )
    print(f"\n=== 최종 답변 ===\n{result['final_response']}")

# [result]
# [planner] 계획 7단계
#   1. 클라우드운영팀의 이번 분기 클라우드 사용 내역 및 비용 데이터를 수집한다
#   2. 수집한 데이터를 서비스별, 리소스별, 월별로 분류하여 비용 구조를 파악한다
#   3. 이번 분기 대비 전 분기 비용을 비교하여 증감 추세와 주요 변동 요인을 분석한다
#   4. 비용 증가 또는 감소의 원인을 식별하고 비정상적인 지출 항목을 확인한다
#   5. 다음 분기 예상 프로젝트, 트래픽 증가, 인프라 확장 계획 등을 조사한다
#   6. 분석 결과와 향후 계획을 반영하여 다음 분기 예산안을 산출한다
#   7. 예산안에 대한 리스크 요인과 절감 방안을 포함한 보고서를 작성한다
# 
# [execute] 클라우드운영팀의 이번 분기 클라우드 사용 내역 및 비용 데이터를 수집한다
# [replan] continue - 첫 번째 단계인 데이터 수집이 완료되었고, 남은 계획들(데이터 분류 및 비용 구조 파악, 전 분기 대비 비교 분석, 비용 변동 원인 식별, 다음 분기 계획 조사, 예산안 산출, 보고서 작성)은 논리적 순서로 잘 구성되어 있으며 원래 요청인 "클라우드 비용 분석 및 다음 분기 예산 추정"을 완수하기 위해 여전히 필요한 단계들입니다. 데이터가 수집되었으므로 이제 분석 단계로 진행하는 것이 적절합니다.
#
# [execute] 수집한 데이터를 서비스별, 리소스별, 월별로 분류하여 비용 구조를 파악한다
# [replan] continue - 이번 분기(Q1) 데이터를 서비스별, 리소스별, 월별로 성공적으로 분류하여 비용 구조를 파악했습니다. AWS가 62%($186K)로 가장 큰 비중을 차지하고 있으며, 서비스별 분석도 완료되었습니다. 다음 분기 예산을 추정하기 위해서는 전 분기와의 비교 분석, 증감 추세 파악, 향후 계획 조사, 그리고 최종 예산안 산출이 필요합니다. 남은 계획이 논리적 순서로 구성되어 있고 원래 요청을 완수하기에 적절하므로 계획을 그대로 진행하는 것이 타당합니다.
#
# [execute] 이번 분기 대비 전 분기 비용을 비교하여 증감 추세와 주요 변동 요인을 분석한다
# [replan] continue - 완료된 단계에서 이번 분기 비용 데이터 수집, 서비스별/리소스별 분류, 전 분기 대비 증감 추세 분석(5.3% 증가)이 완료되었습니다. 남은 계획은 비정상 지출 확인, 다음 분기 계획 조사, 예산안 산출, 보고서 작성으로 구성되어 있으며, 이는 원래 요청인 "다음 분기 예산 추정"을 완성하기 위해 논리적으로 필요한 단계들입니다. 현재까지의 분석 결과를 바탕으로 남은 계획을 순차적으로 진행하면 최종 목표를 달성할 수 있으므로 계획 수정 없이 계속 진행하는 것이 적절합니다.
#
# [execute] 비용 증가 또는 감소의 원인을 식별하고 비정상적인 지출 항목을 확인한다
# [replan] continue - 완료된 단계에서 이번 분기(Q1) 비용 데이터 수집, 서비스별/리소스별 분류, 전 분기 대비 증감 추세 분석, 비용 변동 원인 식별이 모두 완료되었습니다. 현재까지 과거 데이터 분석은 충분히 이루어졌으며, 다음 분기 예산을 추정하기 위해서는 남은 계획대로 (1) 다음 분기 예상 프로젝트 및 인프라 확장 계획 조사, (2) 이를 반영한 예산안 산출, (3) 리스크 요인과 절감 방안을 포함한 최종 보고서 작성이 필요합니다. 남은 계획이 원래 요청을 완수하기에 적절하고 논리적 순서로 구성되어 있어 그대로 진행하는 것이 타당합니다.
#
# [execute] 다음 분기 예상 프로젝트, 트래픽 증가, 인프라 확장 계획 등을 조사한다
# [replan] continue - 완료된 단계들을 통해 현재 분기(Q1) 비용 데이터($300K), 전 분기 대비 증감 추세(5.3% 증가), 비용 변동 요인(EC2 증설, Azure 스토리지 확장 등), 그리고 다음 분기(Q2) 계획(AI/ML 프로젝트, 30% 트래픽 증가 예상 등)이 모두 수집되었습니다. 이제 이 정보들을 종합하여 다음 분기 예산을 산출하고, 리스크 요인과 절감 방안을 포함한 최종 보고서를 작성하는 남은 2단계를 수행하면 원래 요청을 완전히 충족할 수 있습니다. 남은 계획이 논리적으로 타당하고 필요한 모든 선행 정보가 준비되었으므로 계획을 그대로 진행하는 것이 적절합니다.
#
# [execute] 분석 결과와 향후 계획을 반영하여 다음 분기 예산안을 산출한다
# [replan] continue - 모든 핵심 분석 단계가 완료되었고, Q1 실적($300K)을 기반으로 Q2 예산안이 산출되었습니다. 남은 계획인 "예산안에 대한 리스크 요인과 절감 방안을 포함한 보고서 작성"은 원래 요청을 완전히 충족시키기 위해 필요한 마지막 단계입니다. 이 보고서를 통해 예산안의 타당성을 뒷받침하고 경영진에게 의사결정에 필요한 종합적인 정보를 제공할 수 있습니다.
#
# [execute] 예산안에 대한 리스크 요인과 절감 방안을 포함한 보고서를 작성한다
# [replan] finish - 모든 계획 단계가 완료되었습니다. 클라우드운영팀의 이번 분기(Q1) 비용 데이터 수집, 서비스별/리소스별 분류 및 구조 파악, 전 분기 대비 증감 추세 분석, 비용 변동 원인 식별, 다음 분기 계획 조사, 예산안 산출($385K), 그리고 리스크 요인과 절감 방안을 포함한 종합 보고서 작성까지 모두 완료되어 원래 요청사항을 충족하기에 충분한 정보가 모였습니다.
#
# === 최종 답변 ===
# # 클라우드운영팀 Q2 예산 분석 보고서
#
# ## 📊 현황 분석 (Q1 실적)
#
# ### 총 비용: **$300,000**
# - **AWS**: $186,000 (62%)
# - **Azure**: $72,000 (24%)
# - **GCP**: $42,000 (14%)
#
# ### 주요 서비스별 비용
# - **EC2 (컴퓨팅)**: $95,000
# - **Database**: $70,000
# - **Storage**: $45,000
# - **Network**: $35,000
# - **기타**: $55,000
#
# ### 전분기 대비 증감
# - Q4 → Q1: **+5.3% 증가** ($285K → $300K)
# - 주요 증가 요인:
#   - AWS EC2 인스턴스 확장: +$12,000
#   - Azure 스토리지 확장: +$5,000
#   - GCP BigQuery 사용량 급증: +$4,000
#
# ---
#
# ## 🎯 Q2 예산 산출
#
# ### **예상 총 예산: $385,000**
# **(전분기 대비 +28.3% 증가)**
#
# ### 증액 근거
# 1. **신규 AI/ML 프로젝트 런칭** (+$40K)
#    - GPU 인스턴스 및 ML 서비스 비용
#
# 2. **모바일 앱 출시** (+$25K)
#    - 예상 트래픽 30% 증가
#    - CDN 및 API Gateway 확장
#
# 3. **DR(재해복구) 사이트 구축** (+$15K)
#    - 백업 인프라 및 복제 비용
#
# 4. **기존 서비스 성장** (+$5K)
#    - 자연 증가분
#
# ---
#
# ## ⚠️ 주요 리스크 요인
#
# | 리스크 | 영향도 | 예상 추가 비용 |
# |--------|--------|----------------|
# | AI/ML 프로젝트 비용 초과 | 높음 | +$20-30K |
# | 트래픽 예상치 초과 (50% 이상) | 중간 | +$15-20K |
# | 환율 변동 (달러 강세) | 중간 | +$10-15K |
# | 비정상 지출 재발 | 낮음 | +$5-10K |
#
# **→ 리스크 대비 예비비: $50,000 권장**
#
# ---
#
# ## 💡 비용 절감 방안
#
# ### 즉시 실행 가능 (예상 절감: $45K/분기)
# 1. **Reserved Instance 전환** (-$25K)
#    - 현재 On-Demand 사용 중인 안정적 워크로드 전환
#  
# 2. **스토리지 최적화** (-$10K)
#    - 오래된 스냅샷 삭제
#    - Lifecycle 정책 적용
#
# 3. **Right-sizing** (-$8K)
#    - 과다 프로비저닝된 인스턴스 조정
#   
# 4. **미사용 리소스 정리** (-$2K)
#    - Idle 인스턴스 및 EBS 볼륨 제거
#
# ### 중장기 개선 과제
# - 멀티 클라우드 비용 최적화 도구 도입
# - FinOps 문화 정착 및 부서별 비용 책임제 강화
# - 자동 스케일링 정책 고도화
#
# ---
#
# ## 📋 최종 권고사항
#
# ### **Q2 예산안: $385,000 + 예비비 $50,000 = 총 $435,000**
#
# ### 실행 계획
# 1. **즉시**: 비용 절감 방안 실행 → 실질 예산 $340K로 운영
# 2. **월간**: 비용 모니터링 및 이상 지출 알림 체계 구축
# 3. **분기말**: AI/ML 프로젝트 비용 재평가 및 예산 조정
#
# ### 승인 요청 사항
# - Q2 기본 예산: **$385,000**
# - 리스크 예비비: **$50,000** (미사용 시 반환)
# - 비용 절감 목표: **$45,000** 달성 시 인센티브 검토
#
# ---
#
# **보고서 작성일**: 2024년 Q1 종료 시점  
# **다음 리뷰**: Q2 중간 점검 (5월 말)