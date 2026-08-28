# middleware_order.py - 미들웨어 조합의 실행 순서 관찰
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import HumanMessage

load_dotenv()


class TagMiddleware(AgentMiddleware):
    """순서 확인용: 이름표를 붙여 훅 호출 순서를 출력"""

    def __init__(self, tag: str):
        super().__init__()
        self.tag = tag

    @property
    def name(self) -> str:
        # 미들웨어는 이름으로 구분합니다. 같은 클래스를 여러 개 넣으려면 이름이 서로 달라야 합니다
        return f"TagMiddleware_{self.tag}"

    def before_model(self, state, runtime):
        print(f"[{self.tag}] before_model")
        return None

    def after_model(self, state, runtime):
        print(f"[{self.tag}] after_model")
        return None


llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region_name="us-east-1",
)
agent = create_agent(
    model=llm,
    tools=[],
    middleware=[TagMiddleware("A"), TagMiddleware("B"), TagMiddleware("C")],
)
agent.invoke({"messages": [HumanMessage("안녕이라고만 답해줘")]})

# [result]
# [A] before_model
# [B] before_model
# [C] before_model
# [C] after_model
# [B] after_model
# [A] after_model


# Q: 왜 순차적으로 미들웨어가 기다리도록 설계돼있지?
# A: 핵심은 handler가 "알림"이 아니라 "권한"이기 때문입니다. 이걸 실험으로 보여드리는 게 빠르겠습니다.

# [실험 결과]
# 모델이 실제로 받은 입력: '원본 질문 (B가 덧붙임)'                    (호출 1회째)
# [A] 1회차 실패 -> 재시도
# 모델이 실제로 받은 입력: '원본 질문 (B가 덧붙임) (B가 덧붙임)'       (호출 2회째)
#
# 최종 응답: 원본 응답 (B가 가공)
# 여기서 A는 실패 후에도 살아 있었기 때문에 다시 부를 수 있었고, B는 응답이 자기를 거쳐 나가기 때문에 (B가 가공)을 붙일 수 있었습니다. 둘 다 "기다리지 않는" 설계로는 불가능합니다.
#
# 왜 기다리게 설계했나
# 1. 응답이 돌아오는 길에도 각 층을 통과해야 하기 때문입니다.
#
# handler를 부르고 끝이라면 A는 결과를 볼 수 없습니다. 응답을 검사하거나 가공하려면 그 값을 손에 쥐어야 하고, 그러려면 프레임이 남아 있어야 합니다. wrap_*의 존재 이유가 경계의 양쪽을 잡는 것인데, 기다리지 않으면 절반만 잡습니다.
#
# 2. handler는 통보가 아니라 권한입니다.
#
#
# handler(request)          # 1번 → 정상
# handler(request) 반복      # N번 → 재시도
# 아예 안 부름               # 0번 → 단락 (캐시 히트, 차단, 모킹)
# 호출 횟수를 A가 정합니다. 이건 "실행이 A를 잠깐 들렀다 간다"가 아니라 "A가 실행 여부를 쥐고 있다"는 뜻입니다. 그러려면 제어권이 A에게 있어야 하고, 곧 A가 기다린다는 말입니다.
#
# 3. 예외가 스택을 타고 올라와야 합니다.
#
# try: handler(request) except: 가 성립하려면 안쪽 프레임이 바깥쪽 안에 중첩돼 있어야 합니다. 평평한 순차 실행에서는 B의 예외를 A가 잡을 방법이 없습니다.
#
# 4. 기다린다고 낭비되는 게 없습니다.
#
# A가 할 일은 B의 결과에 달려 있습니다. 데이터 의존성이라 병렬화할 여지가 애초에 없습니다. 인위적 직렬화가 아니라 논리적 순서입니다. 반대로 도구 호출들끼리는 서로 독립이라 실제로 병렬로 돕니다 — 앞서 스레드 두 개로 확인한 그것입니다.
#
# 5. 요청 변형이 안쪽으로 흐르기 때문에 순서가 의미를 갖습니다.
#
# 위 실험에서 모델이 받은 건 '원본 질문'이 아니라 '원본 질문 (B가 덧붙임)'이었습니다. B가 고친 요청을 모델이 봅니다. 만약 A와 B가 병렬로 돌면 "누가 고친 요청을 모델이 보는가"가 정의되지 않습니다.
#
# 6. 익숙한 패턴이기도 합니다.
#
# WSGI/ASGI, Express의 next(), Django 미들웨어, 파이썬 데코레이터가 전부 같은 양파 구조입니다. 새로 배울 게 없다는 점도 설계 선택의 이유입니다.