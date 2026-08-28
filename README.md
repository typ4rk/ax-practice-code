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