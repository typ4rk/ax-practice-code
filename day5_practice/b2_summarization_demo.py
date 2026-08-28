# summarization_demo.py - 내장 요약 미들웨어 관찰 (코드 리딩)
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_aws import ChatBedrockConverse
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage

load_dotenv()


def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
        return "".join(parts)
    return content


llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region_name="us-east-1",
)

agent = create_agent(
    model=llm,
    tools=[],
    middleware=[
        SummarizationMiddleware(
            model=llm,
            trigger=("tokens", 500),        # 실습용으로 낮게 잡아 요약을 빨리 관찰
            keep=("messages", 4),            # 최근 4개만 원본 유지
        ),
    ],
    checkpointer=InMemorySaver(),  # 멀티턴이어야 요약을 관찰할 수 있습니다
)

config = {"configurable": {"thread_id": "summary_demo"}}
questions = [
    "사내 어시스턴트가 뭘 할 수 있는지 세 문장으로 설명해줘",
    "LangChain의 장점을 다섯 문장으로 설명해줘",
    "LangGraph와의 차이를 다섯 문장으로 설명해줘",
    "지금까지 대화를 바탕으로 오늘 배울 주제를 추천해줘",
]
for q in questions:
    result = agent.invoke({"messages": [HumanMessage(q)]}, config=config)
    print(f"질문: {q}")
    print(f"  현재 메시지 개수: {len(result['messages'])}")
    # messages는 리스트입니다. 요약이 끼어드는 순간을 보려면 타입과 앞부분만으로 충분합니다.
    for i, message in enumerate(result["messages"]):
        print(f"  [{i}] {type(message).__name__}: {get_text(message)[:80]}")
    print("------------------------------")

# [result]
# 질문: 사내 어시스턴트가 뭘 할 수 있는지 세 문장으로 설명해줘
#   현재 메시지 개수: 2
#   [0] HumanMessage: 사내 어시스턴트가 뭘 할 수 있는지 세 문장으로 설명해줘
#   [1] AIMessage: 사내 어시스턴트는 **업무 관련 질문에 즉각적으로 답변**하여 직원들의 생산성을 높입니다.
#
# **사내 문서, 정책, 절차 등을 검색하고 요약**
# ------------------------------
# 질문: LangChain의 장점을 다섯 문장으로 설명해줘
#   현재 메시지 개수: 4
#   [0] HumanMessage: 사내 어시스턴트가 뭘 할 수 있는지 세 문장으로 설명해줘
#   [1] AIMessage: 사내 어시스턴트는 **업무 관련 질문에 즉각적으로 답변**하여 직원들의 생산성을 높입니다.
#
# **사내 문서, 정책, 절차 등을 검색하고 요약**
#   [2] HumanMessage: LangChain의 장점을 다섯 문장으로 설명해줘
#   [3] AIMessage: **LangChain은 LLM 기반 애플리케이션 개발을 위한 표준화된 프레임워크**를 제공하여 개발 시간을 크게 단축시킵니다.
#
# **다양한 LL
# ------------------------------
# 질문: LangGraph와의 차이를 다섯 문장으로 설명해줘
#   현재 메시지 개수: 6
#   [0] HumanMessage: Here is a summary of the conversation to date:
#
# ## SESSION INTENT
#
# User requeste
#   [1] AIMessage: 사내 어시스턴트는 **업무 관련 질문에 즉각적으로 답변**하여 직원들의 생산성을 높입니다.
#
# **사내 문서, 정책, 절차 등을 검색하고 요약**
#   [2] HumanMessage: LangChain의 장점을 다섯 문장으로 설명해줘
#   [3] AIMessage: **LangChain은 LLM 기반 애플리케이션 개발을 위한 표준화된 프레임워크**를 제공하여 개발 시간을 크게 단축시킵니다.
#
# **다양한 LL
#   [4] HumanMessage: LangGraph와의 차이를 다섯 문장으로 설명해줘
#   [5] AIMessage: **LangChain은 순차적이고 선형적인 워크플로우에 최적화**되어 있는 반면, **LangGraph는 복잡한 분기와 순환이 있는 그래프 구조
# ------------------------------
# 질문: 지금까지 대화를 바탕으로 오늘 배울 주제를 추천해줘
#   현재 메시지 개수: 6
#   [0] HumanMessage: Here is a summary of the conversation to date:
#
# ## SESSION INTENT
#
# User is reque
#   [1] AIMessage: **LangChain은 LLM 기반 애플리케이션 개발을 위한 표준화된 프레임워크**를 제공하여 개발 시간을 크게 단축시킵니다.
#
# **다양한 LL
#   [2] HumanMessage: LangGraph와의 차이를 다섯 문장으로 설명해줘
#   [3] AIMessage: **LangChain은 순차적이고 선형적인 워크플로우에 최적화**되어 있는 반면, **LangGraph는 복잡한 분기와 순환이 있는 그래프 구조
#   [4] HumanMessage: 지금까지 대화를 바탕으로 오늘 배울 주제를 추천해줘
#   [5] AIMessage: 지금까지의 대화 흐름을 보면, 다음과 같은 학습 주제를 추천드립니다:
#
# ## 추천 학습 주제
#
# ### 1. **LangChain 실습: RAG 
# ------------------------------