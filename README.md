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

도구 이름 (예: search_employee)
도구 설명 (함수의 docstring으로 함수 바로 아래에 적는 설명 문자열)
인자 스키마(schema, 인자 이름과 타입과 각 인자의 설명을 정리한 명세)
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