# verify_routing.py - 단일 질문과 복합 질문 검증
from c2_supervisor_assembled import run

if __name__ == "__main__":
    # 단일 질문 3종 (Agent별 1개)
    run("물류플랫폼팀 임직원 명단 조회해줘")            # data_agent만
    run("재택근무는 주 며칠까지 가능해?")               # research_agent만
    run("고마워, 오늘 도움 많이 됐어")                  # general_agent만

    # 복합 질문 (data + research)
    run("클라우드운영팀 GPU 서버 자산 현황을 알려주고, 출장 규정상 식비 한도도 함께 알려줘")


# [result]
# 질문: 물류플랫폼팀 임직원 명단 조회해줘
# [supervisor] 물류플랫폼팀 임직원 명단 조회해줘
# [supervisor] 도구: transfer_to_data_agent({})
# [transfer_to_data_agent] Successfully transferred to data_agent
# [data_agent] 물류플랫폼팀은 총 2명으로 구성되어 있습니다. 박도윤 님은 백엔드 직무를 담당하고 있으며, 최민준 님은 프론트엔드 직무를 담당하고 있습니다.
# [data_agent] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] 물류플랫폼팀 임직원 명단을 조회한 결과입니다:
#
# **물류플랫폼팀 (총 2명)**
# 1. **박도윤** - 백엔드
# 2. **최민준** - 프론트엔드
#
# 추가로 필요하신 정보가 있으시면 말씀해 주세요!
# => 호출 순서: ['data_agent']
#
# 질문: 재택근무는 주 며칠까지 가능해?
# [supervisor] 재택근무는 주 며칠까지 가능해?
# [supervisor] 도구: transfer_to_research_agent({})
# [transfer_to_research_agent] Successfully transferred to research_agent
# [research_agent] 재택근무는 **주 2일까지** 가능합니다.
#
# **근거 문장:**
# "재택근무 규정: 주 2일까지 가능, 팀 필수 출근일(수요일) 제외, 전주 목요일까지 인사 포털 신청(RW-201)"
#
# 참고로 팀 필수 출근일인 수요일은 제외되며, 전주
# [research_agent] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] 재택근무는 **주 2일까지** 가능합니다.
#
# 다만 팀 필수 출근일인 수요일은 제외되며, 재택근무를 원하시면 전주 목요일까지 인사 포털에 신청하셔야 합니다.
# => 호출 순서: ['research_agent']
#
# 질문: 고마워, 오늘 도움 많이 됐어
# [supervisor] 고마워, 오늘 도움 많이 됐어
# [supervisor] 천만에요! 도움이 되었다니 정말 기쁩니다. 😊
#
# 앞으로도 사내 데이터 조회, 규정 검색, 그 외 궁금한 점이 있으시면 언제든지 편하게 물어보세요. 좋은 하루 되세요!
# => 호출 순서: []
#
# 질문: 클라우드운영팀 GPU 서버 자산 현황을 알려주고, 출장 규정상 식비 한도도 함께 알려줘
# [research_agent] 답변드립니다:
#
# **1. 클라우드운영팀 GPU 서버 자산 현황**
# - 담당 범위가 아닙니다. (사내 시스템 데이터는 제 담당이 아닙니다)
#
# **2. 출장 규정상 식비 한도**
# - **국내 출장 식비: 하루 5만원**
#
# **근거 문장:
# [research_agent] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] 클라우드운영팀 GPU 서버 자산 현황을 알려주고, 출장 규정상 식비 한도도 함께 알려줘
# [supervisor] 도구: transfer_to_data_agent({})
# [transfer_to_data_agent] Successfully transferred to data_agent
# [data_agent] **조회 결과 보고드립니다:**
#
# **1. 클라우드운영팀 GPU 서버 자산 현황**
# 클라우드운영팀의 GPU 서버는 총 1대이며, 인프라 엔지니어 이서준님이 NVIDIA A100 80GB 모델을 보유하고 있습니다.
#
# **2. 출장 규정
# [data_agent] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] 도구: transfer_to_research_agent({})
# [transfer_to_research_agent] Successfully transferred to research_agent
# [research_agent] 질문하신 두 가지 사항에 대해 답변드립니다:
#
# ## 1. 클라우드운영팀 GPU 서버 자산 현황
# **담당 범위가 아닙니다.** (사내 자산 현황은 제 담당 업무가 아닙니다)
#
# ## 2. 출장 규정상 식비 한도
# **국내 출장 식비: 하루
# [research_agent] 도구: transfer_back_to_supervisor({})
# [transfer_back_to_supervisor] Successfully transferred back to supervisor
# [supervisor] 질문하신 두 가지 사항에 대해 종합하여 답변드립니다.
#
# ---
#
# ## 📊 클라우드운영팀 GPU 서버 자산 현황
#
# 클라우드운영팀의 GPU 서버는 **총 1대**입니다.
# - **보유자**: 이서준 (인프라 엔지니어)
# - **모델**: N
# => 호출 순서: ['research_agent', 'data_agent']
# ...