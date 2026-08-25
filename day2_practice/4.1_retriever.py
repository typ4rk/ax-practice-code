# 4.1_retriever.py - Retriever 생성과 k값 조정
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # 루트를 import 경로에 추가
from common.util import oneline  # noqa: E402

from dotenv import load_dotenv
from langchain_aws import BedrockEmbeddings
from langchain_chroma import Chroma

from common.util import oneline

load_dotenv()
embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    region_name="us-east-1",
)
db = Chroma(
    collection_name="sds_policies",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

retriever = db.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke("연차 신청은 어떻게 하나요?")
for d in docs:
    print(f"[{d.metadata['source']}] {oneline(d.page_content)}")

print("---------")

# k값에 따른 차이 관찰
for k in [1, 3, 5]:
    r = db.as_retriever(search_kwargs={"k": k})
    hits = r.invoke("연차 이월 규정")
    print(f"k={k}:")
    for h in hits:
        print(f"  [{h.metadata['source']}] {oneline(h.page_content, 30)}")

print("---------")

# MMR - 넓은 질문에서 여러 문서를 고르게
# (Maximal Marginal Relevance, 최대 한계 관련성)은 후보 fetch_k개 중에서 서로 고르게/다양한 k개를 고르므로
mmr = db.as_retriever(search_type="mmr", search_kwargs={"k": 3, "fetch_k": 6})
#print("MMR:", [h.metadata["source"] for h in mmr.invoke("회사 규정 전반")])
docs = mmr.invoke("회사 규정 전반")
for d in docs:
     print(f"[{d.metadata['source']}] {oneline(d.page_content)}")
