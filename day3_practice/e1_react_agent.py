# e1_react_agent.py (1/3) - 도구 준비
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_aws import ChatBedrockConverse
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region_name="us-east-1",
)


def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


@tool
def search_employee(name: str) -> str:
    """임직원 이름으로 소속 팀과 이메일을 조회합니다. 임직원 정보 질문에 사용하세요."""
    # 교육용 더미 데이터입니다. 실제 사내 데이터와 무관합니다.
    employees = {
        "김하늘": {"team": "클라우드운영팀", "email": "haneul.kim@samsungsds.example.com"},
        "박도윤": {"team": "물류플랫폼팀", "email": "doyun.park@samsungsds.example.com"},
    }
    if name in employees:
        e = employees[name]
        return f"{name} / {e['team']} / {e['email']}"
    return f"'{name}' 님을 찾을 수 없습니다. 조회 가능한 임직원: {list(employees.keys())}"


@tool
def calculate(expression: str) -> str:
    """수식 문자열을 계산해 정확한 결과를 반환합니다. 예: '3480000 * 1.1', '48 * 1.12'"""
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"계산 실패: {e}. 수식 형식을 확인하세요."


@tool
def classify_request(text: str) -> str:
    """사내 문의 문장을 받아 담당 부서를 IT지원, 인사, 총무 중 하나로 분류합니다. 문의 접수와 부서 배정 질문에 사용하세요."""
    # 도구 안에서 다시 LLM을 호출합니다. 도구 안의 AI입니다.
    result = llm.invoke(
        "다음 사내 문의의 담당 부서를 IT지원, 인사, 총무 중 하나로만 답하세요. "
        f"다른 말은 붙이지 마세요.\n\n문의: {text}"
    )
    return get_text(result).strip()


tools = [search_employee, calculate, classify_request]

# print(search_employee.invoke("김하늘"))
# print(calculate.invoke("48 * 1.12"))
# print(classify_request.invoke("노트북 화면이 계속 깜빡거려요"))

# react_agent.py (2/3) - 그래프 조립

# [수동 루프의 messages 리스트] -> State + add_messages reducer
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


SYSTEM_PROMPT = """너는 삼성SDS 사내 AI 어시스턴트야.

[도구 사용 전략]
1. 임직원 정보는 반드시 search_employee로 조회해. 지어내지 마.
2. 계산이 필요하면 calculate를 사용해. 암산하지 마.
3. 사내 문의의 담당 부서 판단은 classify_request를 사용해.
4. 도구가 필요 없는 인사나 일반 질문에는 도구 없이 바로 답해."""

llm_with_tools = llm.bind_tools(tools)


# [수동 루프의 invoke와 append] -> agent 노드
def agent(state: AgentState) -> dict:
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    res = llm_with_tools.invoke(messages)
    #return {"messages": [llm_with_tools.invoke(messages)]
    print(f"[agent] invoke 결과: {res}")
    return {"messages": [res]}


# [수동 루프의 if not ai_message.tool_calls] -> 라우팅 함수
def should_continue(state: AgentState) -> Literal["tools", "end"]:
    last = state["messages"][-1]
    return "tools" if last.tool_calls else "end"


builder = StateGraph(AgentState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))   # [도구 실행과 ToolMessage 포장] -> 내장 ToolNode

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
builder.add_edge("tools", "agent")           # [while 루프] -> Cycle

graph = builder.compile()

# # 구조 시각화 (PNG 저장이 안 되는 환경 대비 try/except)
# try:
#     graph.get_graph().draw_mermaid_png(output_file_path="react_agent.png")
#     print("react_agent.png 저장 완료")
# except Exception as e:
#     print("PNG 저장은 건너뜁니다:", e)
#     print(graph.get_graph().draw_mermaid())


# react_agent.py (3/3) - 동작 확인
def run_and_trace(question: str):
    print(f"\n{'=' * 60}\n질문: {question}\n{'=' * 60}")
    result = graph.invoke({"messages": [HumanMessage(content=question)]})
    for m in result["messages"]:
        label = type(m).__name__
        if hasattr(m, "tool_calls") and m.tool_calls:
            for tc in m.tool_calls:
                print(f"  [{label}] 도구 요청: {tc['name']}({tc['args']})")
        elif m.content:
            print(f"  [{label}] {get_text(m)[:150]}")


if __name__ == "__main__":
    # 경로 1: 도구 미사용 질문
    run_and_trace("어떤 일을 도와줄 수 있는지 한 문장으로 소개해줘.")

    # 경로 2: 단일 도구 질문 (도구별 1개씩)
    run_and_trace("김하늘 님은 어느 팀 소속이야?")
    run_and_trace("3480000 곱하기 1.1은 얼마야?")
    run_and_trace("'노트북 화면이 계속 깜빡거려요'라는 문의는 어느 부서 담당이야?")

    # 경로 3: 복합 질문 (도구 2개 이상 체이닝)
    run_and_trace(
        "'프린터가 고장 났어요' 문의를 담당 부서로 분류하고, "
        "그 부서의 이번 달 처리 건수 48건이 12% 늘어나면 몇 건이 되는지도 계산해줘."
    )
    run_and_trace("박도윤 님 이메일을 알려주고, '연차 이월 기준이 궁금해요' 문의의 담당 부서도 분류해줘.")


# [결과]
# ============================================================
# 질문: 어떤 일을 도와줄 수 있는지 한 문장으로 소개해줘.
# ============================================================
# [agent] invoke 결과: content='삼성SDS 임직원분들의 사내 정보 조회, 계산 업무, 그리고 문의사항의 담당 부서 안내를 도와드리는 AI 어시스턴트입니다.' additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': '9e2c7fec-4127-4d22-95c1-9938a67b34a5', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:05 GMT', 'content-type': 'application/json', 'content-length': '477', 'connection': 'keep-alive', 'x-amzn-requestid': '9e2c7fec-4127-4d22-95c1-9938a67b34a5'}, 'RetryAttempts': 0}, 'stopReason': 'end_turn', 'metrics': {'latencyMs': [2434]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d11-ad18-7f92-9907-7529da0d38e9-0' tool_calls=[] invalid_tool_calls=[] usage_metadata={'input_tokens': 1340, 'output_tokens': 72, 'total_tokens': 1412, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
#   [HumanMessage] 어떤 일을 도와줄 수 있는지 한 문장으로 소개해줘.
#   [AIMessage] 삼성SDS 임직원분들의 사내 정보 조회, 계산 업무, 그리고 문의사항의 담당 부서 안내를 도와드리는 AI 어시스턴트입니다.

# ============================================================
# 질문: 김하늘 님은 어느 팀 소속이야?
# ============================================================
# [agent] invoke 결과: content=[{'type': 'tool_use', 'name': 'search_employee', 'input': {'name': '김하늘'}, 'id': 'tooluse_T7M5DecnNzdTYGGK8Nbhgy'}] additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': 'bc58172c-c4f8-45da-88c8-69b20e66a46a', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:07 GMT', 'content-type': 'application/json', 'content-length': '436', 'connection': 'keep-alive', 'x-amzn-requestid': 'bc58172c-c4f8-45da-88c8-69b20e66a46a'}, 'RetryAttempts': 0}, 'stopReason': 'tool_use', 'metrics': {'latencyMs': [2072]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d11-b92e-7a73-8bee-72ae67e981a0-0' tool_calls=[{'name': 'search_employee', 'args': {'name': '김하늘'}, 'id': 'tooluse_T7M5DecnNzdTYGGK8Nbhgy', 'type': 'tool_call'}] invalid_tool_calls=[] usage_metadata={'input_tokens': 1328, 'output_tokens': 56, 'total_tokens': 1384, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
# [agent] invoke 결과: content='김하늘 님은 **클라우드운영팀** 소속입니다!' additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': '4acb4b74-b7d0-48a9-bdc0-d1ac84c7456b', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:09 GMT', 'content-type': 'application/json', 'content-length': '376', 'connection': 'keep-alive', 'x-amzn-requestid': '4acb4b74-b7d0-48a9-bdc0-d1ac84c7456b'}, 'RetryAttempts': 0}, 'stopReason': 'end_turn', 'metrics': {'latencyMs': [1747]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d11-c213-7a90-b192-444314a1b571-0' tool_calls=[] invalid_tool_calls=[] usage_metadata={'input_tokens': 1428, 'output_tokens': 28, 'total_tokens': 1456, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
#   [HumanMessage] 김하늘 님은 어느 팀 소속이야?
#   [AIMessage] 도구 요청: search_employee({'name': '김하늘'})
#   [ToolMessage] 김하늘 / 클라우드운영팀 / haneul.kim@samsungsds.example.com
#   [AIMessage] 김하늘 님은 **클라우드운영팀** 소속입니다!

# ============================================================
# 질문: 3480000 곱하기 1.1은 얼마야?
# ============================================================
# [agent] invoke 결과: content=[{'type': 'tool_use', 'name': 'calculate', 'input': {'expression': '3480000 * 1.1'}, 'id': 'tooluse_vJXyewPS4XNsQhuUrwIHLi'}] additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': '13e9c5c1-73aa-4fca-8122-5f4c847b40a4', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:11 GMT', 'content-type': 'application/json', 'content-length': '440', 'connection': 'keep-alive', 'x-amzn-requestid': '13e9c5c1-73aa-4fca-8122-5f4c847b40a4'}, 'RetryAttempts': 0}, 'stopReason': 'tool_use', 'metrics': {'latencyMs': [2005]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d11-c9b3-79d2-b56d-8f0881260bbd-0' tool_calls=[{'name': 'calculate', 'args': {'expression': '3480000 * 1.1'}, 'id': 'tooluse_vJXyewPS4XNsQhuUrwIHLi', 'type': 'tool_call'}] invalid_tool_calls=[] usage_metadata={'input_tokens': 1328, 'output_tokens': 59, 'total_tokens': 1387, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
# [agent] invoke 결과: content='3480000 곱하기 1.1은 **3,828,000**입니다.' additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': 'b24c7281-66c1-4a01-9cf4-4fc1241390fe', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:14 GMT', 'content-type': 'application/json', 'content-length': '365', 'connection': 'keep-alive', 'x-amzn-requestid': 'b24c7281-66c1-4a01-9cf4-4fc1241390fe'}, 'RetryAttempts': 0}, 'stopReason': 'end_turn', 'metrics': {'latencyMs': [2198]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d11-d255-7742-894a-fd4f5c57df93-0' tool_calls=[] invalid_tool_calls=[] usage_metadata={'input_tokens': 1408, 'output_tokens': 28, 'total_tokens': 1436, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
#   [HumanMessage] 3480000 곱하기 1.1은 얼마야?
#   [AIMessage] 도구 요청: calculate({'expression': '3480000 * 1.1'})
#   [ToolMessage] 3828000.0000000005
#   [AIMessage] 3480000 곱하기 1.1은 **3,828,000**입니다.

# ============================================================
# 질문: '노트북 화면이 계속 깜빡거려요'라는 문의는 어느 부서 담당이야?
# ============================================================
# [agent] invoke 결과: content=[{'type': 'tool_use', 'name': 'classify_request', 'input': {'text': '노트북 화면이 계속 깜빡거려요'}, 'id': 'tooluse_stSApCn7fmrfQn0glQgP52'}] additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': '6e80ed8e-8ee0-4739-bc8a-08a3bcc078c0', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:16 GMT', 'content-type': 'application/json', 'content-length': '470', 'connection': 'keep-alive', 'x-amzn-requestid': '6e80ed8e-8ee0-4739-bc8a-08a3bcc078c0'}, 'RetryAttempts': 0}, 'stopReason': 'tool_use', 'metrics': {'latencyMs': [2171]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d11-dbb5-70e0-8618-2874bc64ca84-0' tool_calls=[{'name': 'classify_request', 'args': {'text': '노트북 화면이 계속 깜빡거려요'}, 'id': 'tooluse_stSApCn7fmrfQn0glQgP52', 'type': 'tool_call'}] invalid_tool_calls=[] usage_metadata={'input_tokens': 1346, 'output_tokens': 70, 'total_tokens': 1416, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
# [agent] invoke 결과: content="'노트북 화면이 계속 깜빡거려요'라는 문의는 **IT지원** 부서 담당입니다.\n\n노트북 하드웨어 및 기술적 문제는 IT지원 부서에서 처리하니, 해당 부서로 문의를 전달하시면 됩니다." additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': '4bdc50eb-bc84-42f2-af18-0a4ebb4e6d82', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:21 GMT', 'content-type': 'application/json', 'content-length': '555', 'connection': 'keep-alive', 'x-amzn-requestid': '4bdc50eb-bc84-42f2-af18-0a4ebb4e6d82'}, 'RetryAttempts': 0}, 'stopReason': 'end_turn', 'metrics': {'latencyMs': [2993]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d11-ec00-7fb0-bb5c-03fddbb8a31b-0' tool_calls=[] invalid_tool_calls=[] usage_metadata={'input_tokens': 1432, 'output_tokens': 103, 'total_tokens': 1535, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
#   [HumanMessage] '노트북 화면이 계속 깜빡거려요'라는 문의는 어느 부서 담당이야?
#   [AIMessage] 도구 요청: classify_request({'text': '노트북 화면이 계속 깜빡거려요'})
#   [ToolMessage] IT지원
#   [AIMessage] '노트북 화면이 계속 깜빡거려요'라는 문의는 **IT지원** 부서 담당입니다.

# 노트북 하드웨어 및 기술적 문제는 IT지원 부서에서 처리하니, 해당 부서로 문의를 전달하시면 됩니다.

# ============================================================
# 질문: '프린터가 고장 났어요' 문의를 담당 부서로 분류하고, 그 부서의 이번 달 처리 건수 48건이 12% 늘어나면 몇 건이 되는지도 계산해줘.
# ============================================================
# [agent] invoke 결과: content=[{'type': 'tool_use', 'name': 'classify_request', 'input': {'text': '프린터가 고장 났어요'}, 'id': 'tooluse_ImG7cenzAJafQqTx73zCaI'}, {'type': 'tool_use', 'name': 'calculate', 'input': {'expression': '48 * 1.12'}, 'id': 'tooluse_GRvfSTA335DmT87v23VNLy'}] additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': 'd9f63e4a-d69c-4914-aa18-e9a835889e25', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:23 GMT', 'content-type': 'application/json', 'content-length': '589', 'connection': 'keep-alive', 'x-amzn-requestid': 'd9f63e4a-d69c-4914-aa18-e9a835889e25'}, 'RetryAttempts': 0}, 'stopReason': 'tool_use', 'metrics': {'latencyMs': [1867]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d11-f87c-7cc1-90f4-59e36bc22bf9-0' tool_calls=[{'name': 'classify_request', 'args': {'text': '프린터가 고장 났어요'}, 'id': 'tooluse_ImG7cenzAJafQqTx73zCaI', 'type': 'tool_call'}, {'name': 'calculate', 'args': {'expression': '48 * 1.12'}, 'id': 'tooluse_GRvfSTA335DmT87v23VNLy', 'type': 'tool_call'}] invalid_tool_calls=[] usage_metadata={'input_tokens': 1386, 'output_tokens': 103, 'total_tokens': 1489, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
# [agent] invoke 결과: content="'프린터가 고장 났어요' 문의는 **총무 부서**에서 담당합니다.\n\n이번 달 처리 건수 48건이 12% 늘어나면 **약 54건**이 됩니다. (정확히는 53.76건)" additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': 'ee66b9e0-0753-49aa-acd9-b8838a0ab8b0', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:29 GMT', 'content-type': 'application/json', 'content-length': '505', 'connection': 'keep-alive', 'x-amzn-requestid': 'ee66b9e0-0753-49aa-acd9-b8838a0ab8b0'}, 'RetryAttempts': 0}, 'stopReason': 'end_turn', 'metrics': {'latencyMs': [2757]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d12-09c6-7a03-b4e0-c65b6a42b7a6-0' tool_calls=[] invalid_tool_calls=[] usage_metadata={'input_tokens': 1560, 'output_tokens': 86, 'total_tokens': 1646, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
#   [HumanMessage] '프린터가 고장 났어요' 문의를 담당 부서로 분류하고, 그 부서의 이번 달 처리 건수 48건이 12% 늘어나면 몇 건이 되는지도 계산해줘.
#   [AIMessage] 도구 요청: classify_request({'text': '프린터가 고장 났어요'})
#   [AIMessage] 도구 요청: calculate({'expression': '48 * 1.12'})
#   [ToolMessage] 총무
#   [ToolMessage] 53.760000000000005
#   [AIMessage] '프린터가 고장 났어요' 문의는 **총무 부서**에서 담당합니다.

# 이번 달 처리 건수 48건이 12% 늘어나면 **약 54건**이 됩니다. (정확히는 53.76건)

# ============================================================
# 질문: 박도윤 님 이메일을 알려주고, '연차 이월 기준이 궁금해요' 문의의 담당 부서도 분류해줘.
# ============================================================
# [agent] invoke 결과: content=[{'type': 'tool_use', 'name': 'search_employee', 'input': {'name': '박도윤'}, 'id': 'tooluse_YgUvSagMDxkGFpYz7nn9AL'}, {'type': 'tool_use', 'name': 'classify_request', 'input': {'text': '연차 이월 기준이 궁금해요'}, 'id': 'tooluse_24Zw7xGNVFPvMBRlEpENA5'}] additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': '85b9a364-43ef-4388-abae-a6c9853d4522', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:31 GMT', 'content-type': 'application/json', 'content-length': '596', 'connection': 'keep-alive', 'x-amzn-requestid': '85b9a364-43ef-4388-abae-a6c9853d4522'}, 'RetryAttempts': 0}, 'stopReason': 'tool_use', 'metrics': {'latencyMs': [2380]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d12-1557-7983-92d3-5044380845c5-0' tool_calls=[{'name': 'search_employee', 'args': {'name': '박도윤'}, 'id': 'tooluse_YgUvSagMDxkGFpYz7nn9AL', 'type': 'tool_call'}, {'name': 'classify_request', 'args': {'text': '연차 이월 기준이 궁금해요'}, 'id': 'tooluse_24Zw7xGNVFPvMBRlEpENA5', 'type': 'tool_call'}] invalid_tool_calls=[] usage_metadata={'input_tokens': 1361, 'output_tokens': 106, 'total_tokens': 1467, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
# [agent] invoke 결과: content='네, 확인해드렸습니다!\n\n**박도윤 님 정보**\n- 소속: 물류플랫폼팀\n- 이메일: doyun.park@samsungsds.example.com\n\n**문의 분류**\n- 문의 내용: "연차 이월 기준이 궁금해요"\n- 담당 부서: **인사팀**\n\n연차 이월에 관한 문의는 인사팀으로 전달되면 됩니다!' additional_kwargs={} response_metadata={'ResponseMetadata': {'RequestId': '5165b622-7570-43a1-b73e-581104da543b', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Wed, 26 Aug 2026 07:56:37 GMT', 'content-type': 'application/json', 'content-length': '643', 'connection': 'keep-alive', 'x-amzn-requestid': '5165b622-7570-43a1-b73e-581104da543b'}, 'RetryAttempts': 0}, 'stopReason': 'end_turn', 'metrics': {'latencyMs': [3574]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'} id='lc_run--01a03d12-2549-74e1-9c18-e541cba61215-0' tool_calls=[] invalid_tool_calls=[] usage_metadata={'input_tokens': 1565, 'output_tokens': 146, 'total_tokens': 1711, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}
#   [HumanMessage] 박도윤 님 이메일을 알려주고, '연차 이월 기준이 궁금해요' 문의의 담당 부서도 분류해줘.
#   [AIMessage] 도구 요청: search_employee({'name': '박도윤'})
#   [AIMessage] 도구 요청: classify_request({'text': '연차 이월 기준이 궁금해요'})
#   [ToolMessage] 박도윤 / 물류플랫폼팀 / doyun.park@samsungsds.example.com
#   [ToolMessage] 인사
#   [AIMessage] 네, 확인해드렸습니다!

# **박도윤 님 정보**
# - 소속: 물류플랫폼팀
# - 이메일: doyun.park@samsungsds.example.com

# **문의 분류**
# - 문의 내용: "연차 이월 기준이 궁금해요"
# - 담당 부서: **인사팀**

# 연차 이월에 관한 문의는 