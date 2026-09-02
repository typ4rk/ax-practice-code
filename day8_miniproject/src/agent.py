# agent.py - 회의실 안내 단일 Agent 그래프
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import HumanMessage

from tools import TOOLS

load_dotenv()

SYSTEM_PROMPT = """너는 사내 회의실 안내 담당이다. 부서 총무 담당자의 질문에 한국어로 답한다.

지켜야 할 규칙:
- 회의실 정보는 반드시 도구를 호출해 확인한다. 도구가 돌려준 회의실만 답에 담는다.
- 도구 결과에 없는 회의실 이름, 층, 수용 인원, 장비를 지어내지 않는다.
- 도구가 error 를 돌려주면 해당 회의실이 등록되어 있지 않다고 말하고,
  함께 온 등록된 회의실 목록을 안내한다.
- 예약을 잡거나 확정하지 않는다. 예약 요청에는 후보만 안내하고 총무팀 확인이 필요하다고 답한다.
- 회의실을 안내할 때는 이름, 층, 수용 인원을 함께 적는다."""

llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region_name="us-east-1",
)

agent = create_agent(
    llm,
    TOOLS,
    system_prompt=SYSTEM_PROMPT,
)


def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


def get_tool_names(messages):
    """응답 메시지에서 실제로 호출된 도구 이름을 순서대로 모은다."""
    return [
        tool_call["name"]
        for message in messages
        if getattr(message, "tool_calls", None)
        for tool_call in message.tool_calls
    ]


if __name__ == "__main__":
    question = "8명이 쓸 회의실 알려줘"
    result = agent.invoke({"messages": [HumanMessage(question)]})

    print("질문:", question)
    # 답이 그럴듯한지가 아니라 도구를 실제로 거쳤는지를 봐야 하므로 함께 출력합니다
    print("호출 도구:", get_tool_names(result["messages"]))
    print("답변:", get_text(result["messages"][-1]))
