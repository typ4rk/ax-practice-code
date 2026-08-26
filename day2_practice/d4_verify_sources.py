# 4.4_verify_sources.py - 근거 문서를 함께 반환
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # 루트를 import 경로에 추가
from common.util import oneline  # noqa: E402

from langchain_core.runnables import RunnableParallel
from rag_chain import rag_chain, retriever

# 참고
# rag_chain = (
#     {"context": retriever | format_docs, "question": RunnablePassthrough()}
#     | prompt
#     | llm
#     | StrOutputParser()
# )

rag_with_sources = RunnableParallel(
    answer=rag_chain,
    sources=retriever | (lambda docs: sorted({d.metadata["source"] for d in docs})),
)
result = rag_with_sources.invoke("물류플랫폼팀 박도윤입니다. 해외 출장 숙박비 한도가 얼마인가요?")
print(oneline(result["answer"]))
print("근거 문서:", result["sources"])