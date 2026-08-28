# logging_middleware.py - 모든 요청과 응답을 agent_log.jsonl에 기록
import json
import datetime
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


def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


class LoggingMiddleware(AgentMiddleware):
    """모델 호출 전후를 agent_log.jsonl 파일에 기록하는 미들웨어"""

    def _write(self, record: dict) -> None:
        record["time"] = datetime.datetime.now().isoformat()
        with open("agent_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def before_model(self, state, runtime):
        """모델 호출 전: 마지막 입력 메시지를 기록합니다."""
        last = state["messages"][-1] if state["messages"] else None
        if last:
            self._write({
                "event": "before_model",
                "message_type": type(last).__name__,
                "preview": get_text(last)[:80],
            })
        return None  # State 변경 없음

    def after_model(self, state, runtime):
        """모델 호출 후: 응답 타입, 도구 호출 결정, 토큰 사용량을 기록합니다."""
        last = state["messages"][-1]
        record = {"event": "after_model", "message_type": type(last).__name__}
        if hasattr(last, "tool_calls") and last.tool_calls:
            record["tool_calls"] = [t["name"] for t in last.tool_calls]
        if hasattr(last, "usage_metadata") and last.usage_metadata:
            record["total_tokens"] = last.usage_metadata.get("total_tokens", 0)
        self._write(record)
        return None


if __name__ == "__main__":
    llm = ChatBedrockConverse(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-east-1",
    )
    agent = create_agent(
        model=llm,
        tools=[search_employee],
        middleware=[LoggingMiddleware()],
    )
    #result = agent.invoke({"messages": [HumanMessage("김하늘 소속 팀 알려줘")]})
    result = agent.invoke({"messages": [HumanMessage("서울과 부산 거리는?")]})
    print("최종 응답:", get_text(result["messages"][-1]))

# [result]
# 최종 응답: 김하늘 님은 **클라우드운영팀**에 소속되어 있습니다.
#
# agent_log.jsonl 파일 로그
# {"event": "before_model", "message_type": "HumanMessage", "preview": "김하늘 소속 팀 알려줘", "time": "2026-08-28T10:50:27.780412"}
# {"event": "after_model", "message_type": "AIMessage", "tool_calls": ["search_employee"], "total_tokens": 740, "time": "2026-08-28T10:50:30.287597"}
# {"event": "before_model", "message_type": "ToolMessage", "preview": "김하늘 / 클라우드운영팀 / haneul.kim@samsungsds.example.com", "time": "2026-08-28T10:50:30.291137"}
# {"event": "after_model", "message_type": "AIMessage", "total_tokens": 817, "time": "2026-08-28T10:50:31.962097"}

# [result2]
# 최종 응답: 서울과 부산 사이의 거리는 대략 다음과 같습니다:
#
# - **직선 거리**: 약 325km
# - **도로 거리**: 약 400-450km (경로에 따라 다름)
#   - 경부고속도로 이용 시: 약 400km
#   - 일반 국도 이용 시: 약 450km 이상
# - **철도 거리**: 약 417km (KTX 경부선 기준)
#
# **이동 시간**:
# - KTX: 약 2시간 30분~3시간
# - 자동차(고속도로): 약 4~5시간
# - 고속버스: 약 4~5시간
#
# 실제 이동 거리와 시간은 출발지와 도착지의 정확한 위치, 이용하는 경로, 교통 상황에 따라 달라질 수 있습니다.
#
# agent_log.jsonl 파일 로그
# {"event": "before_model", "message_type": "HumanMessage", "preview": "서울과 부산 거리는?", "time": "2026-08-28T10:55:21.456012"}
# {"event": "after_model", "message_type": "AIMessage", "total_tokens": 949, "time": "2026-08-28T10:55:28.199702"}
