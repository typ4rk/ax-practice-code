# hook_trace.py - 네 가지 훅의 호출 순서 관찰
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_aws import ChatBedrockConverse
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

load_dotenv()


@tool
def search_employee(name: str) -> str:
    """삼성SDS 임직원 디렉터리에서 이름으로 직원 정보를 조회한다."""
    # 교육용 더미 데이터입니다
    fake_db = {
        "김하늘": "김하늘 / 클라우드운영팀 / haneul.kim@samsungsds.example.com",
        "박도윤": "박도윤 / 물류플랫폼팀 / doyun.park@samsungsds.example.com",
    }
    return fake_db.get(name, f"{name}을(를) 찾을 수 없습니다.")


class HookTraceMiddleware(AgentMiddleware):
    """모든 훅에 print를 넣어 호출 순서를 관찰하는 미들웨어"""

    def before_model(self, state, runtime):
        print("[1] before_model: 모델 호출 직전")
        return None

    def wrap_model_call(self, request, handler):
        # wrap_* 계열은 handler를 직접 부릅니다. 여러 번 부르면 재시도,
        # 안 부르면 모델 호출을 건너뛰는 단락(short-circuit)이 됩니다.
        print("[2] wrap_model_call: 모델 호출 직전")
        response = handler(request)
        print("[3] wrap_model_call: 모델 응답 직후")
        return response

    def after_model(self, state, runtime):
        print("[4] after_model: 모델 호출 직후")
        return None

    def wrap_tool_call(self, request, handler):
        print("[5] wrap_tool_call: 도구 실행 직전")
        result = handler(request)
        print("[6] wrap_tool_call: 도구 실행 직후")
        return result


llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region_name="us-east-1",
)

agent = create_agent(
    model=llm,
    tools=[search_employee],
    middleware=[HookTraceMiddleware()],
)

def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


result = agent.invoke({"messages": [HumanMessage("김하늘 정보 조회해줘")]})
print("최종 응답:", get_text(result["messages"][-1]))

# [result]
# [1] before_model: 모델 호출 직전
# [2] wrap_model_call: 모델 호출 직전
# [3] wrap_model_call: 모델 응답 직후
# [4] after_model: 모델 호출 직후   <-- 여기서 모델이 search_employ 호출을 결정
# [5] wrap_tool_call: 도구 실행 직전
# [6] wrap_tool_call: 도구 실행 직후
# [1] before_model: 모델 호출 직전  <-- 도구 결과를 들고 모델을 다시 호출!!!
# [2] wrap_model_call: 모델 호출 직전
# [3] wrap_model_call: 모델 응답 직후
# [4] after_model: 모델 호출 직후
# 최종 응답: 김하늘 직원의 정보를 조회했습니다:
#
# - **이름**: 김하늘
# - **소속**: 클라우드운영팀
# - **이메일**: haneul.kim@samsungsds.example.com
