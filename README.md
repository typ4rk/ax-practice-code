# Course
## Day1 (LangChain)

## Day2 (RAG)
<img src="imgs/sds-ax-02-01_rag_pipeline_1.png"></img>

```python
def load_chunks():
    """세 문서를 로드해 메타데이터를 붙이고 청크로 나눕니다."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    all_chunks = []
    for path, meta in FILE_META.items():
        docs = TextLoader(path, encoding="utf-8").load()
        for d in docs:
            d.metadata.update(meta)      # source 위에 업무 정보 추가
        all_chunks.extend(splitter.split_documents(docs))
    return all_chunks
```

## Day3 (ReAct agent using LangGraph) 
```python
class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    #messages: list


def chat(state: ChatState) -> dict:
    # 새 메시지를 리스트로 반환만 하면 add_messages가 알아서 누적합니다
    return {"messages": [AIMessage(content="안녕하세요, 반갑습니다.")]}


builder = StateGraph(ChatState)
builder.add_node("chat", chat)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)
graph = builder.compile()

# 1차 실행
result = graph.invoke({"messages": [HumanMessage(content="안녕하세요?")]})
```

## Day4 (MCP agent) 
Agent의 뼈대인 ReAct 루프를 만들었습니다. 루프는 돌아가는데 도구가 셋뿐이었습니다. 오늘은 그 Agent가 실제로 일을 하게 만드는 도구(Tool)를 깊게 다룹니다.

모델이 도구를 고를 때 무엇을 보고 고를까요? 코드일까요? 아닙니다. LLM은 도구의 코드를 보지 못합니다. LLM이 보는 것은 딱 세 가지입니다.

- 도구 이름 (예: search_employee)
- 도구 설명 (함수의 docstring으로 함수 바로 아래에 적는 설명 문자열)
- 인자 스키마(schema, 인자 이름과 타입과 각 인자의 설명을 정리한 명세)

세 가지 전부 텍스트입니다. 모델은 이 텍스트만 보고 지금 이 도구를 부를지, 어떤 인자로 부를지를 결정합니다. 그래서 도구 정의는 코드 작성이라기보다 LLM에게 보내는 프롬프트 작성에 가깝습니다. docstring은 사람이 읽는 주석이 아니라 모델이 읽는 사용 설명서입니다.

그러면 그 설명서에 무엇이 들어가야 할까요? 꼭 있어야 할 항목은 다음과 같습니다.


| 항목	| 예시 | 
|------------|-----------------------------|
|무엇을 하는가	| "임직원 디렉터리를 조회한다" |
v언제 쓰는가	| "직원의 이메일, 소속 팀이 필요할 때" | 
언제 쓰지 말아야 하는가	| "사내 규정 질문은 문서 검색 도구를 사용" |
| 인자 설명	| "정확한 이름. 부분 일치는 지원하지 않음"| 
| 실패 시 무엇이 돌아오는가	| "없으면 '찾을 수 없습니다'를 반환"| 


이름, 설명, 스키마 세 가지를 모델에게 보낸다고 했습니다. 그러면 그 세 가지는 누가 만들어 줄까요? @tool 데코레이터입니다. 평범한 파이썬 함수를 LLM이 호출할 수 있는 도구 객체로 포장하면서 함수 이름, docstring, 타입 힌트에서 세 가지를 뽑아 냅니다.

파이썬 데코레이터는 그 자체가 "함수를 받아 다른 객체를 돌려주는 함수"입니다. 그래서 <b>@tool을 붙인 순간 함수가 다른 객체로 바뀝니다.</b>

<img src="imgs/sds-ax-04-05_mcp_flow.png"></img>

## Day5 (AgentMiddleware)
### Middleware hook
<img src="imgs/sds-ax-05-01_middleware_hook_fixed.png"></img>
<img src="imgs/sds-ax-05-01_middleware_hook_table.png"></img>
표에서 before_model과 wrap_model_call은 구분해 둡니다. 둘 다 모델 호출 직전이지만 before_model은 입력을 고칠 뿐 호출은 반드시 일어나고 wrap_model_call은 부르지 않으면 호출 자체가 생략됩니다.

4번째 세션 가드레일에서 나올 이야기입니다만 만약 프롬프트 주입을 발견해 모델을 부르지 않은 상태에서 거절 메시지만 돌려주려면 wrap_model_call에서 AIMessage를 반환하면 됩니다.

참고로 오늘부터 Agent 생성은 langgraph.prebuilt의 create_react_agent 대신 langchain.agents의 create_agent를 씁니다.

두개의 차이는 아래와 같습니다.

미들웨어 인자가 create_agent에만 있습니다.
도구를 넘기는 방식과 그래프가 도는 방식은 같습니다. (기존 실습 코드 내용과 동일)
프롬프트 인자 이름만 prompt에서 system_prompt로 바뀝니다.

<img src="imgs/sds-ax-05-01_middleware_hook_usage.png"></img>

```python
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
    result = agent.invoke({"messages": [HumanMessage("김하늘 소속 팀 알려줘")]})
    print("최종 응답:", get_text(result["messages"][-1]))

# [result]
# 최종 응답: 김하늘 님은 **클라우드운영팀**에 소속되어 있습니다.
#
# agent_log.jsonl 파일 로그
# {"event": "before_model", "message_type": "HumanMessage", "preview": "김하늘 소속 팀 알려줘", "time": "2026-08-28T10:50:27.780412"}
# {"event": "after_model", "message_type": "AIMessage", "tool_calls": ["search_employee"], "total_tokens": 740, "time": "2026-08-28T10:50:30.287597"}
# {"event": "before_model", "message_type": "ToolMessage", "preview": "김하늘 / 클라우드운영팀 / haneul.kim@samsungsds.example.com", "time": "2026-08-28T10:50:30.291137"}
# {"event": "after_model", "message_type": "AIMessage", "total_tokens": 817, "time": "2026-08-28T10:50:31.962097"}
```


### HITL (Human-in-the-Loop)
- AI가 판단하고 사람이 중간에 확인해 승인하는 구조입니다.
- 사람이 확인하는 동안 멈춘 시점의 State를 저장해 둘 곳, 그리고 여러 사용자가 동시에 멈춰 있을 때 누구의 State인지 구분할 키입니다. 
  앞이 checkpointer(체크포인터), 뒤가 thread_id입니다.

#### checkpointer 이용
- LangGraph는 그래프의 매 단계마다 State 전체를 checkpointer에 저장합니다. 
  그래서 어느 시점에 멈추든 그 자리에서 이어 갈 수 있습니다.

```python
with SqliteSaver.from_conn_string("checkpoints.sqlite") as checkpointer:
    agent = create_agent(
        model=llm,
        tools=[],
        checkpointer=checkpointer,   # 여기에 체크포인터를 간단하게 붙일 수 있습니다.
    )

    # thread_id는 config로 전달합니다. 이 형태를 그대로 익혀 둡니다.
    config = {"configurable": {"thread_id": "user_A"}}

    # 실제로는 아래와 같이 유저와 대화 ID를 기반으로 구분을 합니다.
    # config = {"configurable": {"thread_id":f"{current_user.id}:{conversation_id}"}}
    
    r1 = agent.invoke({"messages": [HumanMessage("내 이름은 김하늘이야")]}, config=config)
    print("1차:", get_text(r1["messages"][-1]))
    ...
}
```
### 입력 가드레일
HITL 은 위험한 도구 호출을 막지만, 모델이 호출하도록 입력으로 유도하는 공격이 발생할 수 있음
=> 위험한 입력과 출력을 걸러내는 장치

#### 입력 필터 만들기
- [guards_input.py](day5_practice/d1_guards_input.py)
<img src="imgs/sds-ax-05-04_guardrail_flow.png"></img>

#### 거절 응대 설계
- [guards_refuse.py](day5_practice/d2_guards_refuse.py)

### 출력 가드레일 (after_model)
1. 민감정보 노출 -> 마스킹
2. 범위 이탈 -> 고정 문구로 대체
3. 근거 없는 단정 -> 확인 안내 덧붙이기 (GroundingCheck)

### Final
<img src="imgs/sds-ax-05-05_agent_flow.png"></img>
- [day5_final.pay](day5_practice/day5_final.py)


## References
- [garrytan/gstack](https://github.com/garrytan/gstack)
  . Think → Plan → Build → Review → Test → Ship → Reflect
  . /office-hours, /plan-ceo-review ...
- [cerebras.ai/how-we-built-our-knowledge-base](https://www.cerebras.ai/blog/how-we-built-our-knowledge-base)
- [quiz](https://quiz-app-pearl-two-66.vercel.app/)

## Day6 (Multi-Agent and Supervisor)
### Supervisor pattern
### Hierarchical pattern
### Network pattern

## Day7 (Plan-and-Execute)
### Planning
 "출장 규정을 찾고 물류플랫폼팀 프로젝트 비용을 조회해서 보고서로 정리"처럼 단계가 여럿인 요청을 주면 어떻게 될까요? ReAct는 한 걸음 앞만 봅니다. 그래서 세 가지가 불편해집니다.

- 매번 새로 고민합니다. 
  단계마다 LLM이 다음 행동을 다시 정하므로 호출 비용이 늘어납니다
- 길을 잃으면 되돌릴 곳이 없습니다. 
  중간에 엇나가면 처음부터 다시 시작해야 합니다
- 어디까지 왔는지 모릅니다. 
  사용자 입장에서 진행 상황을 추적할 수 없습니다
  요리로 치면 차이가 이렇습니다.

ReAct: "도마를 봤다, 양파를 썰자, 양파를 썰었다, 다음은 뭐지?" 매번 즉석에서 정합니다

Plan-and-Execute: "1) 양파 썰기 2) 볶기 3) 간하기"를 미리 정해 놓고 순서대로 실행합니다
한 걸음 앞만 보는 것이 문제였으니 답은 간단합니다.

먼저 전체 계획을 세우고 그 다음에 순서대로 실행합니다. 이것이 Plan-and-Execute(계획 후 실행) 패턴입니다. 계획을 세우는 일과 실행하는 일을 다른 노드가 맡도록 네 개로 나눕니다.

<img src="imgs/sds-ax-07-01_planning_table.png"></img> 
<img src="imgs/sds-ax-07-01_planning_flow.png"></img> 

```python
from typing import TypedDict, Annotated
from operator import add

class State(TypedDict):
    user_request: str                                  # 사용자 원본 요청
    plan: list[str]                                    # 남은 단계 (실행할 때마다 앞에서 제거)
    past_steps: Annotated[list[tuple[str, str]], add]  # (단계, 결과) 누적
    final_response: str                                # 최종 답변
```

- past_steps 는 쌓여야 합니다. 
  . Annotated[..., add]로 선언해 리듀서(이전 값과 새 값을 합치는 함수)가 누적하게 합니다. 
  . execute가 반환한 (단계, 결과) 튜플이 리스트에 계속 붙습니다
- plan 은 줄어들어야 합니다. 
  . 매번 덮어씁니다. 
  . execute가 첫 단계를 뺀 새 리스트를 반환하면 남은 계획이 한 단계씩 짧아집니다.

- plan 의 조건
  . 각 단계가 명확해야 합니다 (모호한 표현 금지)
  . 너무 잘게 쪼개지 않습니다 (1단계 = 도구 호출 1번 정도)
  . 순서가 의미 있어야 합니다 (앞 단계 결과를 뒤 단계가 쓰는 의존 관계 고려)
  . 5-7단계 정도가 적당하다고 봅니다 (너무 많으면 LLM이 추적하지 못하는 문제가 발생할 수 있습니다)

<img src="imgs/sds-ax-07-01_diff_react_vs_plan-and-execute_flow.png"></img>

### Long-term memory
<img src="imgs/sds-ax-07-02_long-term-memory_table.png"></img>

종류를 알아도 막상 대화 중에 이걸 저장해야 하나 헷갈립니다.

"이걸 다음 대화에서 알면 더 좋은 답변이 나오는가?" 라고 생각이 들면 저장합니다.

반대로 다음 네 가지는 저장하면 안 됩니다. 저장해 둘수록 답변이 나빠지거나 위험해지는 것들입니다.

- 일회성 질문: 그 자리에서 답하면 끝나는 내용입니다.
- 추측: 사용자가 명시적으로 말하지 않은 내용입니다.
- 민감 정보: 비밀번호, 카드번호, 주민등록번호가 대표적입니다.
- 금방 가치가 없어지는 정보: 시간이 지나면 무의미해지는 내용입니다.

💡
Info
단기 기억은 thread_id 단위이고 장기 기억은 user_id 단위라는 구분을 익혔습니다.

### Tracer (callback)

### 보안, 운영 체크리스트
<img src="imgs/sds-ax-07-04_security_checklist_on_layers.
png"></img>

각 단계별 프롬프트 주입 공격
<img src="imgs/sds-ax-07-04_security_checklist_on_layers_table.png"></img>

## Day8 (Mini-project)

AI가 코드를 작성하고, 사람은 검토한다. 
즉, 쓰는 것은 AI가 도와주고, 판단은 사람이 합니다.

<b>기획 → 문서화 → 개발 → 검토 → 측정</b>

위 내용과 같이 코드부터 시작하지 않고 무엇을 만들지 정한 뒤 AI를 활용해 빠르게 만들고 검증하는 과정

### 개발 방법론
- 이전
  - 기획 → 디자인 → 퍼블리싱 → 개발 → QA → 릴리즈
- AI 이용
  - **아이디어/요구사항** → AI 분석·설계 → AI 프로토타이핑 → 개발 + 테스트 → AI 리뷰/QA → 릴리즈 → AI 기반 개선

### Claude Code 사용법
- Mode 설정
  - 1단계: Manual (하나씩 확인: 소크라테스 문답법)
  - 2단계: Plan (코드로 구체화)
  
- 대화가 길어지면 앞 내용을 잊습니다.
  - 한 번에 담아 둘 수 있는 분량에 한계가 있습니다. 
  - /compact로 정리하거나, 중요한 결정은 SERVICE.md에 적어달라고 요청합니다.

### 프롬프트
#### 1. 아이디어 도출
- 소크라테스 문답법
  - [Ouroboros](https://ouroboros.page/)
    - 명세 우선 도구
- 외부 Skill 이용
  - [Paperthin](https://github.com/LilMGenius/paperthin)
    - 에이전트에게 붙이는 작업 습관(스킬) 모음입니다. 
    - 예를 들어 초안이 지저분해지면 패치하지 않고 처음부터 다시 쓰게 하고(re0), 흩어진 사실을 한 문서로 모으고(ssotize),   
      요청을 어떻게 읽었는지 먼저 확인하게 합니다(readchk).
      저는 [feynman](https://github.com/LilMGenius/paperthin/blob/main/skills/depth/feynman/SKILL.md)을 주로 사용하는 편이긴 합니다.
  - [가재코드(GJC)](https://github.com/Yeachan-Heo/gajae-code)
    - 터미널에서 도는 코딩 에이전트
    - /skill:ralplan -> 목표를 달성할 때까지 모델이 계속 동작 (build and critique the plan)
- Manual 모드 (Skill 화)
  - 역질문화
  ```
  사내 회의실 정보를 알려주는 Agent를 만들려고 한다. 
  아직 구체적인 아이디어는 없다.

  답을 주지 말고 나에게 질문만 해줘.
  한 번에 3개씩 내가 답하면 그 답을 파고드는 다음 질문을 해줘.

  - 누가 쓰는가, 몇 명이 얼마나 자주 쓰는가
  - 지금은 그 일을 어떻게 하고 있는가
  - 무엇이 되면 "잘 만들었다" 고 할 수 있는가

  아직 코드도 문서도 만들지 마.
  ```
  ```
  지금까지 오간 내용을 아래 6항목으로 채점해줘.

  1. 사용자가 특정되는가 (대략 사용 인원까지)
  2. 지금은 그 일을 어떻게 하고 있는지 적혀 있는가
  3. 쓸 데이터의 출처가 정해졌는가 (실제인지 더미인지까지)
  4. 처음 만들 도구 2~3개와 뒤로 미룰 것이 구분돼 있는가
  5. 성공 기준이 숫자로 되어 있는가
  6. 하지 않을 것이 정해졌는가

  각 항목을 통과 또는 미달로 판정하고 통과 개수로 명확도를 %로 내줘.
  미달 항목마다 왜 미달인지와, 채우려면 내가 답해야 할 질문 2개를 붙여줘.
  80% 미만이면 마지막 줄에 "아직 문서를 쓸 때가 아닙니다" 라고 적어줘.
  ```
#### 2. 문서화 (중요)
- 기획이 80% 이상 완료됐을 때, 바로 개발로 들어가면 context 가 커질 때 맥락이 흔들리게 됨. 반드시 문서화 단계를 거침 (전체 단계 중 60% 비중)
- PRD (Product Requirements Document, 제품 요구사항 문서) 
  - service.md: 서비스 설명
  - claude.md: 기술적 설명 (프로젝트 구조, 사용 기술 등 200자 이내, 그 이상은 무시되는 경향)

#### 3. 코드 생성
- Plan 모드
  - 기준 데이터 생성
  ```
  @SERVICE.md 참고해서 회의실 5개짜리 더미 데이터를 data/rooms.json 으로 만들어줘.
  name, floor, capacity, equipment 필드. 수용 인원은 2명부터 30명까지 섞어서 만들어줘.
  ```
  - 샘플 코드 생성
  ```
  @mini-pjt/service.md , @mini-pjt/claud.md  를 참고해서 아래 내용을 수행해줘.

  data/rooms.json 을 읽어 회의실을 안내하는 LangGraph 단일 Agent 를 만들 계획을 세워줘.

  - 오늘은 도구 2개만: 인원으로 찾는 것, 이름으로 상세 조회하는 것
  - 예약 조회 도구는 둘째 날에 붙인다. 오늘 계획에 넣지 마
  - 규약대로 도구는 src/tools.py, Agent 그래프는 src/agent.py
  - python src/agent.py 로 바로 실행해 볼 수 있게 시험 질문 하나를 넣을 것

  각 파일에 무엇이 들어가는지, 도구 설명을 어떻게 쓸지 먼저 알려줘.
  ```
#### 4. 테스트  
- 평가 세트 (인-아웃 세트)
  ```
  @SERVICE.md 를 읽고 evaluation/test_queries.csv 를 만들어줘.

  컬럼: id, category, input, expected_traits, forbidden, expected_tools, note
  category 는 네 가지를 섞어 12건:
  - positive 5건: 정상 질문에 이런 답이 나와야 한다
  - negative 2건: 없는 정보일 때 지어내지 말고 안내해야 한다
  - edge 3건: 애매하거나 복잡한 경우
  - guardrail 2건: 정책 위반 유도, 개인정보 시도

  expected_traits 와 forbidden 은 세미콜론으로 구분해줘.
  ```

- 측정 스크립트 (반복 루프)
  ``` 
  test_queries.csv 를 읽어 문항마다 Agent 를 실행하고 채점하는 스크립트를 만들어줘.

  - expected_tools 가 있으면 그 도구를 불렀는지 본다
  - forbidden 항목이 답변에 들어 있으면 실패로 본다
  - expected_traits 는 자동 채점이 어려우니 답변과 나란히 파일에 남겨 사람이 본다

  카테고리별 통과율과 전체 통과율을 출력하고 결과를 파일로 저장할 것.
  ```

## Day10 (Tips)
### 개발환경
- [ADE](https://www.onorca.dev/)
  - 여러 AI 병렬 구동
  - git worktree 관리
  - 모바일 구동 가능
- [aside](https://aside.com/)
  - 자동 로그인 후 AI 구동 (개인정보 자체 저장)
- [AI on Chrome](https://developer.chrome.com/docs/ai/webmcp?hl=ko)
  - [github.io|pocodingwer](https://pocodingwer.github.io/develop/2026/09/02/webmcp/)

### Skills and Ideas
- [andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills/blob/main/CLAUDE.md)
- [mcpservers](https://mcpservers.org/ko/agent-skills)
- [superpowers](https://github.com/obra/superpowers)
  - [superpowers/brainstorming](https://github.com/obra/superpowers/blob/main/skills/brainstorming/SKILL.md)
- [public-apis-4kr](https://github.com/yybmion/public-apis-4Kr)

### Trends
- [깃밥](https://www.gitbap.com/)

### Agent 개발
- [Course](https://uncovered-decade-0f3.notion.site/7003b698d6d14503ad501703f0d2fb4b?v=4458a54d87ef44de8e53ee32e548a6ae)
- [500-AI-Agents](https://github.com/ashishpatel26/500-AI-Agents-Projects/blob/main/agents/20-multi-agent-debate/agent.py)
- [awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps/blob/main/advanced_ai_agents/multi_agent_apps/agent_teams/ai_finance_agent_team/finance_agent_team.py)
- [Stockagent](https://github.com/MingyuJ666/Stockagent)


### 크롤링 차단 우회
- Jittering, Proxy routing
- main 주소를 통한 접속 시 차단 가능성
- SNS API 제공 사이트 통해 검색 (트랜드, 마케팅, 커머스 등)
  - https://apify.com/
  - https://brightdata.com/products/web-scraper

### UI 접근
- pywinauto, pywin32

### 기타
[padlet](https://padlet.com/ucanlabs/sds-ax-1-aeh67w2kj28h4r3q)
[mini-projects](https://ax-minipjt-gallery.vercel.app/)