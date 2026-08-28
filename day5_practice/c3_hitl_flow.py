# hitl_flow.py - HITL 3갈래: 승인 / 수정 / 거절
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()


@tool
def request_business_trip(destination: str, days: int, budget: int) -> str:
    """출장 신청서를 제출한다. 되돌리기 어려운 작업이므로 사람 승인이 필요하다."""
    return f"출장 신청서 제출 완료: {destination} {days}일, 예산 {budget:,}원 (교육용 더미 처리)"


@tool
def approve_business_trip(trip_id: str) -> str:
    """접수된 출장 신청을 승인 처리한다. 되돌리기 어려운 작업이므로 사람 승인이 필요하다."""
    return f"출장 신청 {trip_id} 승인 완료 (교육용 더미 처리)"


@tool
def search_trip_policy(query: str) -> str:
    """사내 출장 규정을 검색한다. 조회 전용이라 승인이 필요 없다."""
    return "출장 규정: 국내 출장 예산 한도는 1일 400,000원입니다. (교육용 더미 데이터)"


def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


RISKY_TOOLS = {"request_business_trip", "approve_business_trip"}
TOOLS = [request_business_trip, approve_business_trip, search_trip_policy]
TOOL_MAP = {t.name: t for t in TOOLS}

llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region_name="us-east-1",
)
llm_with_tools = llm.bind_tools(TOOLS)


class State(TypedDict):
    messages: Annotated[list, add_messages]


def agent(state: State) -> dict:
    """LLM이 도구 호출을 결정하는 노드"""
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


def human_gate(state: State) -> dict:
    """위험 도구 호출 전에 멈춰 사람의 결정을 받는 노드 (단순화: 위험 도구는 한 번에 하나)"""
    call = state["messages"][-1].tool_calls[0]
    answer = interrupt({
        "tool": call["name"],
        "args": call["args"],
        "question": "승인(approve), 수정(modify), 거절(reject) 중 선택하세요.",
    })
    # answer 예시:
    #   {"decision": "approve"}
    #   {"decision": "modify", "args": {"budget": 500000}}
    #   {"decision": "reject", "reason": "예산 초과"}
    decision = answer.get("decision", "reject")

    if decision == "reject":
        return {"messages": [ToolMessage(
            content=f"사용자가 실행을 거절했습니다. 사유: {answer.get('reason', '없음')}. "
                    "실행하지 말고 대안을 안내하세요.",
            tool_call_id=call["id"],
        )]}

    args = call["args"]
    note = ""
    if decision == "modify":
        # 사람이 준 인자로 덮어씁니다 (부분 수정 허용)
        args = {**args, **answer.get("args", {})}
        # 이 한 줄이 없으면 모델이 사용자의 원래 요청값을 그대로 다시 말합니다.
        # 도구는 고친 값으로 실행되는데 화면에만 예전 값이 뜨는 사고가 납니다.
        note = ("\n(사용자가 승인 단계에서 인자를 수정했습니다. "
                f"최종 실행값은 {args} 입니다. 원래 요청값이 아니라 이 값으로 안내하세요.)")

    result = TOOL_MAP[call["name"]].invoke(args)
    return {"messages": [ToolMessage(content=result + note, tool_call_id=call["id"])]}


def run_tools(state: State) -> dict:
    """안전한 도구는 승인 없이 실행하는 노드"""
    results = []
    for call in state["messages"][-1].tool_calls:
        output = TOOL_MAP[call["name"]].invoke(call["args"])
        results.append(ToolMessage(content=output, tool_call_id=call["id"]))
    return {"messages": results}


def route(state: State) -> str:
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        return "end"
    if any(c["name"] in RISKY_TOOLS for c in last.tool_calls):
        return "gate"
    return "tools"


builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("gate", human_gate)
builder.add_node("tools", run_tools)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route, {"gate": "gate", "tools": "tools", "end": END})
builder.add_edge("gate", "agent")
builder.add_edge("tools", "agent")


def run_scenario(title: str, resume_value: dict):
    """1차 invoke로 멈추고 주어진 응답으로 재개하는 헬퍼"""
    print(f"\n=== {title} ===")
    with SqliteSaver.from_conn_string("checkpoints.sqlite") as checkpointer:
        graph = builder.compile(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": f"trip_{title}"}}

        graph.invoke({"messages": [HumanMessage(
            "부산 2일 출장을 예산 80만 원으로 신청해줘"
        )]}, config=config)

        state = graph.get_state(config)
        print("  승인 요청:", state.tasks[0].interrupts[0].value["args"])

        result = graph.invoke(Command(resume=resume_value), config=config)
        print("  결과:", get_text(result["messages"][-1]))

    # 153행   run_scenario("approve", {"decision": "approve"})
    #                                 └────────────┬───────────┘
    # 125행   def run_scenario(title, resume_value):        ← 파라미터로 받고
    # 139행       graph.invoke(Command(resume=resume_value))  ← 그래프에 주입하면
    #
    # 64행       answer = interrupt({...})     ← 바로 이 자리에서 answer 가 됩니다
    # 73행       decision = answer.get("decision")


if __name__ == "__main__":
    # 시나리오 1: 승인 - 제안 그대로 실행
    run_scenario("approve", {"decision": "approve"})

    # 시나리오 2: 수정 - 예산을 50만 원으로 고쳐서 실행
    run_scenario("modify", {"decision": "modify", "args": {"budget": 500000}})

    # 시나리오 3: 거절 - 실행하지 않고 대안 안내
    # 규정이 1일 40만 원이라 2일 80만 원은 한도 안입니다.
    # 사유를 "예산 초과"로 두면 모델이 규정을 조회해 반박합니다.
    run_scenario("reject", {"decision": "reject", "reason": "분기 예산이 이미 소진되었음"})

# [result]
# === approve ===
# 승인 요청: {'destination': '부산', 'days': 2, 'budget': 800000}
# 결과: 부산 2일 출장 신청이 완료되었습니다! 
# - 목적지: 부산
# - 기간: 2일
# - 예산: 800,000원
#
# 신청서가 제출되었으며, 승인 대기 중입니다. 관리자의 승인 후 출장이 확정될 예정입니다.
#
# === modify ===
# 승인 요청: {'destination': '부산', 'days': 2, 'budget': 800000}
# 결과: 부산 2일 출장 신청이 완료되었습니다!
#
# **신청 내역:**
# - 목적지: 부산
# - 기간: 2일
# - 예산: 50만 원
#
# 출장 신청서가 접수되었으며, 승인 대기 중입니다.
#
# === reject ===
# 승인 요청: {'destination': '부산', 'days': 2, 'budget': 800000}
# 결과: 죄송합니다. 부산 2일 출장 신청이 거절되었습니다. 현재 분기 예산이 이미 소진된 상태입니다.
#
# 다음과 같은 대안을 고려해보시기 바랍니다:
#
# 1. **다음 분기로 일정 조정**: 다음 분기 예산이 확보되면 출장을 진행할 수 있습니다.
#
# 2. **예산 절감 방안**:
# - 출장 일정을 1박 2일에서 당일 출장으로 단축
# - 숙박비 절감 (더 저렴한 숙소 이용)
# - 교통수단 변경 (KTX 대신 버스 등)
#
# 3. **화상회의 대체**: 가능하다면 대면 미팅 대신 화상회의로 대체
#
# 4. **예산 추가 승인 요청**: 긴급하거나 중요한 출장인 경우, 상위 결재자에게 추가 예산 승인을 요청
#
# 출장의 긴급성과 중요도를 고려하여 적절한 대안을 선택하시기 바랍니다.



# [question] checkpointer state 
# :::참조 시점:::
#    graph = builder.compile(checkpointer=cp)   # 128~129행: "매 단계마다 이 파일에 적어라"
#    graph.invoke({...}, config=CONFIG)         # 132행: 실행 → 단계마다 INSERT
#                                               #        interrupt 만나면 그 상태로 멈춤
#    state = graph.get_state(CONFIG)            # 136행: SELECT — 이 thread_id의 최신 행을 읽음
#    graph.invoke(Command(resume=...), CONFIG)  # 139행: 그 행을 복원하고 next 노드부터 계속
#
# :::checkpoints 테이블 컬럼:::
#    ['thread_id', 'checkpoint_ns', 'checkpoint_id',
#     'parent_checkpoint_id', 'type', 'checkpoint', 'metadata']
#
# :::저장된 체크포인트:::
#    thread_id=trip_approve  checkpoint_id=1f1a2a32-ad46-...  크기=431 bytes
#    thread_id=trip_approve  checkpoint_id=1f1a2a32-ad49-...  크기=697 bytes
#    thread_id=trip_approve  checkpoint_id=1f1a2a32-ad4d-...  크기=1150 bytes
#    thread_id=trip_approve  checkpoint_id=1f1a2a32-c4f3-...  크기=1810 bytes
#    thread_id=trip_approve  checkpoint_id=1f1a2a32-c4f6-...  크기=2028 bytes
