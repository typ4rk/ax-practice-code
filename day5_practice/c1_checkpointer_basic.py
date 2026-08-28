# checkpointer_basic.py - SQLite 체크포인터와 thread_id 기초
#
# HITL (Human-in-the-Loop)
# - AI가 판단하고 사람이 중간에 확인해 승인하는 구조입니다.
# - 사람이 확인하는 동안 멈춘 시점의 State를 저장해 둘 곳, 그리고 여러 사용자가 동시에 멈춰 있을 때 누구의 State인지 구분할 키입니다. 
#   앞이 checkpointer(체크포인터), 뒤가 thread_id입니다.
# 
# checkpointer 이용
# - LangGraph는 그래프의 매 단계마다 State 전체를 checkpointer에 저장합니다. 
#   그래서 어느 시점에 멈추든 그 자리에서 이어 갈 수 있습니다.
#
# - 체크포인터가 보관하는 것은 마지막 상태 하나가 아닙니다. 단계마다 하나씩 쌓입니다. 
#   그래서 목록을 꺼내 특정 시점을 고르고 그 지점부터 다시 실행할 수 있습니다. 
#   이것을 타임트래블(time travel)이라고 부릅니다.
#
# - 실제 상황에서 요청과 승인 사이에 몇 시간에서 며칠이 흐를 수 있습니다.
#   09:00  웹 서버가 1차 invoke → interrupt → 슬랙으로 승인 요청 발송
#      => (서버 재배포, 스케일 인/아웃, 프로세스 교체가 일어남)
#   14:30  팀장이 슬랙 버튼 클릭 → 다른 서버 인스턴스가 2차 invoke
#      => 14:30에 응답한 서버는 09:00의 그 프로세스가 아닙니다. 그래도 이어지는 건 State가 SQLite(실무에선 Postgres)에 있기 때문입니다. 이게 c2:56 "체크포인터 필수"의 진짜 의미입니다.

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_aws import ChatBedrockConverse
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage

load_dotenv()

llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region_name="us-east-1",
)

# SqliteSaver: 파일에 저장하므로 스크립트를 껐다가 다시 켜도 대화가 유지됩니다
def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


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

    r2 = agent.invoke({"messages": [HumanMessage("내 이름이 뭐였지?")]}, config=config)
    print("2차(같은 thread):", get_text(r2["messages"][-1]))

    config_b = {"configurable": {"thread_id": "user_B"}}
    r3 = agent.invoke({"messages": [HumanMessage("내 이름이 뭐였지?")]}, config=config_b)
    print("3차(다른 thread):", get_text(r3["messages"][-1]))

    # [result]
    # 1차: 안녕하세요, 김하늘님! 만나서 반갑습니다. 😊
    # 무엇을 도와드릴까요?
    #
    # 2차(같은 thread): 김하늘님이라고 소개해주셨어요! 😊
    #
    # 3차(다른 thread): 죄송하지만, 저는 당신의 이름을 알지 못합니다. 우리의 대화가 이제 막 시작되었고, 당신이 이전에 이름을 말씀해주신 적이 없기 때문입니다.
    # 이름을 알려주시면 대화에서 그렇게 불러드리겠습니다. 😊

    ############################################################################
    # 이 thread의 체크포인트 목록 (최신순)
    # 주의: SqliteSaver는 with 블록을 벗어나면 연결을 닫습니다.
    #       아래 코드가 블록 밖에 있으면 ProgrammingError: Cannot operate on a closed database.
    for snap in agent.get_state_history(config):
        print(snap.config["configurable"]["checkpoint_id"], len(snap.values["messages"]))

    # 돌아가고 싶은 시점의 config를 그대로 넘기면 그 상태에서 이어서 실행됩니다
    past = list(agent.get_state_history(config))[2]     # 2단계 전
    r4 = agent.invoke(None, config=past.config)
    print("4차(과거 시점에서 재실행):", get_text(r4["messages"][-1]))

    # 그 시점의 State를 고쳐서 다시 실행할 수도 있습니다
    # update_state는 '새로 만들어진 체크포인트의 config'를 돌려줍니다. 그걸로 이어서 실행합니다
    new_config = agent.update_state(past.config, {"messages": [HumanMessage("질문을 바꿉니다")]})
    r5 = agent.invoke(None, config=new_config)
    print("5차(State 수정 후 재실행):", get_text(r5["messages"][-1]))

    # [result2]
    # 1차: 안녕하세요, 김하늘님! 반갑습니다. 😊
    # 무엇을 도와드릴까요?
    #
    # 2차(같은 thread): 김하늘님이라고 소개해주셨어요! 😊
    # 3차(다른 thread): 죄송하지만, 저는 당신의 이름을 알지 못합니다. 우리가 이전에 대화를 나눈 적이 있다면, 저는 이전 대화 내용을 기억하지 못합니다. 각 대화는 새로운 세션으로 시작되기 때문입니다.
    #
    # 이름을 알려주시면 대화하는 동안 그 이름으로 불러드릴 수 있습니다!
    # 1f1a29be-366e-6872-8004-314f05dab626 4
    # 1f1a29be-2230-6deb-8003-315f30cb8ba7 3
    # 1f1a29be-222e-6910-8002-1394930c771e 2
    # 1f1a29be-2223-6c28-8001-020ff3f3031e 2
    # 1f1a29be-0cad-6718-8000-7285be0a34d7 1
    # 1f1a29be-0ca9-6691-bfff-cc15daab766e 0
    # 4차(과거 시점에서 재실행): 김하늘님이라고 말씀하셨어요! 😊
    # 5차(State 수정 후 재실행): 질문을 바꿉니다