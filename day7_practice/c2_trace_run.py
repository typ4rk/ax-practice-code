"""trace_run.py - 6일차 그래프에 추적 붙이기"""
import asyncio
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from c1_local_tracer import FileTracer, get_text
from b2_final_scenario_memory import build_app   # 6일차 checkpoint의 Supervisor 그래프를 만드는 함수

load_dotenv()
tracer = FileTracer("trace.jsonl")


async def main():
    # MCP 도구를 비동기로 가져오므로 그래프도 await로 만들고 ainvoke로 실행합니다
    # build_app 호출 결과
    # => return supervisor.compile(checkpointer=checkpointer, store=store)
    #   - checkpointer (# )단기 기억): thread_id 단위 대화 흐름
    #   - store (장기 기억): user_id 단위 사용자 기억

    app = await build_app()
    result = await app.ainvoke(
        {"messages": [HumanMessage(content="김하늘 님의 소속 팀과 지급 자산을 알려줘")]},        
        {"configurable": {"thread_id": "trace-demo"}, "callbacks": [tracer]}, ## callbacks 지정!!!
    )
    print(get_text(result["messages"][-1]))


asyncio.run(main())

# [result]
# ---
#
# **[김하늘 님 정보 조회 결과]**
#
# **📋 소속 정보**
# - **소속 팀**: 클라우드운영팀
# - **직급**: 팀장
#
# **💼 지급 자산**
# 1. **갤럭시북4 프로 노트북** (자산번호: A-1001)
# 2. **뷰피니티 S8 모니터** (자산번호: A-1006)
#
# **총 지급 자산**: 2개
#
# ---
#
# **[데이터 출처]**: 사내 인사·자산 관리 시스템

# Log 파일 (trace.jsonl)
# {"event": "llm_start", "run_id": "01a05ad9-a308-7792-8545-1582b6edd6af", "input": ["너는 삼성SDS 사내 어시스턴트의 Supervisor다.\n[배분 기준]\n- 임직원, 자산, 프로젝트 등 사내 시스템 데이터 조회는 data_agent\n- 연차, 재택근무, 출장 등 사내 규정 문서 검색은 research_agent\n- 그 외 인사말, 잡담은 general_agent\n[규칙]\n- 직접 답을 지어내지 말고 반드시 담당 Agent를 통해 확인하라", "김하늘 님의 소속 팀과 지급 자산을 알려줘"], "ts": "2026-09-01 11:43:27"}
# {"event": "llm_end", "run_id": "01a05ad9-a308-7792-8545-1582b6edd6af", "output": "김하늘 님의 소속 팀과 지급 자산 정보를 조회하겠습니다.", "latency_s": 2.44, "usage": {"input_tokens": 945, "output_tokens": 76, "total_tokens": 1021, "input_token_details": {"cache_creation": 0, "cache_read": 0}}, "ts": "2026-09-01 11:43:30"}
# {"event": "tool_start", "run_id": "01a05ad9-aca8-7ff3-ae70-c0342106e9b7", "tool": "transfer_to_data_agent", "input": "{}", "ts": "2026-09-01 11:43:30"}
# {"event": "tool_end", "run_id": "01a05ad9-aca8-7ff3-ae70-c0342106e9b7", "output": "Command(graph='__parent__', update={'messages': [HumanMessage(content='김하늘 님의 소속 팀과 지급 자산을 알려줘', additional_kwargs={}, response_metadata={}, id='85f4ac19-aefb-4ab3-a87b-c3f3fa84876c'), AIMessage(conte", "latency_s": 0.0, "ts": "2026-09-01 11:43:30"}
# {"event": "llm_start", "run_id": "01a05ad9-acaf-70a3-96ac-c61ec1a2574e", "input": ["너는 삼성SDS 사내 데이터 조회 전문가다. 임직원, 자산, 프로젝트 조회만 담당한다.\n개인은 search_employee, 팀 명단과 인원수는 list_team_members를 쓴다.\n반드시 도구로 조회한 결과에 근거해 답하고, 한 문단으로 정리해 보고하라.\n담당 범위 밖 질문에는 '담당 범위가 아닙니다'라고만 답하라.", "김하늘 님의 소속 팀과 지급 자산을 알려줘", "김하늘 님의 소속 팀과 지급 자산 정보를 조회하겠습니다.", "Successfully transferred to data_agent"], "ts": "2026-09-01 11:43:30"}
# {"event": "llm_end", "run_id": "01a05ad9-acaf-70a3-96ac-c61ec1a2574e", "output": "", "latency_s": 3.39, "usage": {"input_tokens": 2203, "output_tokens": 56, "total_tokens": 2259, "input_token_details": {"cache_creation": 0, "cache_read": 0}}, "ts": "2026-09-01 11:43:33"}
# {"event": "tool_start", "run_id": "01a05ad9-b9f4-7003-ac57-448047d41242", "tool": "search_employee", "input": "{'name': '김하늘'}", "ts": "2026-09-01 11:43:33"}
# {"event": "tool_end", "run_id": "01a05ad9-b9f4-7003-ac57-448047d41242", "output": "content=[{'type': 'text', 'text': '{\"id\": 1, \"name\": \"김하늘\", \"team\": \"클라우드운영팀\", \"role\": \"팀장\", \"email\": \"haneul.kim@samsungsds.example.com\"}', 'id': 'lc_f47ed2da-a5a8-4dff-9569-65fe4645706c'}] name='sea", "latency_s": 1.87, "ts": "2026-09-01 11:43:35"}
# {"event": "llm_start", "run_id": "01a05ad9-c143-7520-87f0-a05f8245ac02", "input": ["너는 삼성SDS 사내 데이터 조회 전문가다. 임직원, 자산, 프로젝트 조회만 담당한다.\n개인은 search_employee, 팀 명단과 인원수는 list_team_members를 쓴다.\n반드시 도구로 조회한 결과에 근거해 답하고, 한 문단으로 정리해 보고하라.\n담당 범위 밖 질문에는 '담당 범위가 아닙니다'라고만 답하라.", "김하늘 님의 소속 팀과 지급 자산을 알려줘", "김하늘 님의 소속 팀과 지급 자산 정보를 조회하겠습니다.", "Successfully transferred to data_agent", "", "{\"id\": 1, \"name\": \"김하늘\", \"team\": \"클라우드운영팀\", \"role\": \"팀장\", \"email\": \"haneul.kim@samsungsds.example.com\"}"], "ts": "2026-09-01 11:43:35"}
# {"event": "llm_end", "run_id": "01a05ad9-c143-7520-87f0-a05f8245ac02", "output": "", "latency_s": 1.86, "usage": {"input_tokens": 2326, "output_tokens": 56, "total_tokens": 2382, "input_token_details": {"cache_creation": 0, "cache_read": 0}}, "ts": "2026-09-01 11:43:37"}
# {"event": "tool_start", "run_id": "01a05ad9-c889-7f40-859d-a55176676583", "tool": "get_asset", "input": "{'owner': '김하늘'}", "ts": "2026-09-01 11:43:37"}
# {"event": "tool_end", "run_id": "01a05ad9-c889-7f40-859d-a55176676583", "output": "content=[{'type': 'text', 'text': '{\\n  \"count\": 2,\\n  \"assets\": [\\n    {\\n      \"asset_id\": \"A-1001\",\\n      \"type\": \"노트북\",\\n      \"model\": \"갤럭시북4 프로\",\\n      \"owner\": \"김하늘\",\\n      \"status\": \"사용중\"\\n", "latency_s": 2.09, "ts": "2026-09-01 11:43:39"}
# {"event": "llm_start", "run_id": "01a05ad9-d0b3-76a0-8299-e8e7523c506a", "input": ["너는 삼성SDS 사내 데이터 조회 전문가다. 임직원, 자산, 프로젝트 조회만 담당한다.\n개인은 search_employee, 팀 명단과 인원수는 list_team_members를 쓴다.\n반드시 도구로 조회한 결과에 근거해 답하고, 한 문단으로 정리해 보고하라.\n담당 범위 밖 질문에는 '담당 범위가 아닙니다'라고만 답하라.", "김하늘 님의 소속 팀과 지급 자산을 알려줘", "김하늘 님의 소속 팀과 지급 자산 정보를 조회하겠습니다.", "Successfully transferred to data_agent", "", "{\"id\": 1, \"name\": \"김하늘\", \"team\": \"클라우드운영팀\", \"role\": \"팀장\", \"email\": \"haneul.kim@samsungsds.example.com\"}", "", "{\n  \"count\": 2,\n  \"assets\": [\n    {\n      \"asset_id\": \"A-1001\",\n      \"type\": \"노트북\",\n      \"model\": \"갤럭시북4 프로\",\n      \"owner\": \"김하늘\",\n      \"status\": \"사용중\"\n    },\n    {\n      \"asset_id\": \"A-1006\",\n   "], "ts": "2026-09-01 11:43:39"}
# {"event": "llm_end", "run_id": "01a05ad9-d0b3-76a0-8299-e8e7523c506a", "output": "김하늘 님은 클라우드운영팀 소속 팀장이며, 현재 갤럭시북4 프로 노트북(A-1001)과 뷰피니티 S8 모니터(A-1006) 총 2개의 자산을 사용 중입니다.", "latency_s": 2.38, "usage": {"input_tokens": 2545, "output_tokens": 93, "total_tokens": 2638, "input_token_details": {"cache_creation": 0, "cache_read": 0}}, "ts": "2026-09-01 11:43:41"}
# {"event": "llm_start", "run_id": "01a05ad9-da07-7a12-a2c3-4d4bb7d9c33f", "input": ["너는 삼성SDS 사내 어시스턴트의 Supervisor다.\n[배분 기준]\n- 임직원, 자산, 프로젝트 등 사내 시스템 데이터 조회는 data_agent\n- 연차, 재택근무, 출장 등 사내 규정 문서 검색은 research_agent\n- 그 외 인사말, 잡담은 general_agent\n[규칙]\n- 직접 답을 지어내지 말고 반드시 담당 Agent를 통해 확인하라", "김하늘 님의 소속 팀과 지급 자산을 알려줘", "김하늘 님의 소속 팀과 지급 자산 정보를 조회하겠습니다.", "Successfully transferred to data_agent", "김하늘 님은 클라우드운영팀 소속 팀장이며, 현재 갤럭시북4 프로 노트북(A-1001)과 뷰피니티 S8 모니터(A-1006) 총 2개의 자산을 사용 중입니다.", "Transferring back to supervisor", "Successfully transferred back to supervisor"], "ts": "2026-09-01 11:43:41"}
# {"event": "llm_end", "run_id": "01a05ad9-da07-7a12-a2c3-4d4bb7d9c33f", "output": "---\n\n**[김하늘 님 정보 조회 결과]**\n\n**📋 소속 정보**\n- **소속 팀**: 클라우드운영팀\n- **직급**: 팀장\n\n**💼 지급 자산**\n1. **갤럭시북4 프로 노트북** (자산번호: A-1001)\n2. **뷰피니티 S8 모니터** (자산번호: A-1006)\n\n**총 지급 자산**: 2개\n\n---\n\n**[데이터 출처]**: 사내 인사·자산 ", "latency_s": 3.98, "usage": {"input_tokens": 1194, "output_tokens": 175, "total_tokens": 1369, "input_token_details": {"cache_creation": 0, "cache_read": 0}}, "ts": "2026-09-01 11:43:45"}
