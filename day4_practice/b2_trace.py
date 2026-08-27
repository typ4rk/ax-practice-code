# trace.py - messages 리스트를 순회하며 실행 과정을 표 형태로 출력
import json
from langchain_core.messages import HumanMessage
from b1_toolnode_parallel import graph   # 지난 실습부분에서 사용한 그래프를 그대로 사용


def get_text(message):
    """ChatBedrockConverse는 content를 블록 리스트로 주기도 하므로 텍스트만 모아 반환합니다."""
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


def print_trace(result: dict):
    """messages 리스트를 순회하며 실행 과정을 표 형태로 출력."""
    #print(result["messages"])

    print(f"{'순서':<4} {'타입':<10} {'내용'}")
    print("-" * 70)
    for i, m in enumerate(result["messages"], start=1):   # 순서를 1부터 세도록 시작값 지정
        if m.type == "human":
            print(f"{i:<4} {'사용자':<10} {get_text(m)}")
        elif m.type == "ai" and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                print(f"{i:<4} {'도구요청':<10} {tc['name']} args={json.dumps(tc['args'], ensure_ascii=False)}")
        elif m.type == "tool":
            print(f"{i:<4} {'도구결과':<10} [{m.name}] {get_text(m)[:60]}")
        elif m.type == "ai":
            print(f"{i:<4} {'최종답변':<10} {get_text(m)[:60]}")


if __name__ == "__main__":
    result = graph.invoke({"messages": [HumanMessage(content="서울 온도를 100으로 나눈 값은?")]})
    #result = graph.stream({"messages": [HumanMessage(content="서울 온도를 100으로 나눈 값은?")]}, , stream_mode="updates")
    print_trace(result)

# [result]
# [HumanMessage(content='서울 온도를 100으로 나눈 값은?', additional_kwargs={}, response_metadata={}, id='ee1991d8-8bf8-464b-b6a0-fbb1c5a072aa'), AIMessage(content=[{'type': 'tool_use', 'name': 'get_temperature', 'input': {'city': '서울'}, 'id': 'tooluse_SL22z8TrJ4iLl2RC6K5L7i'}], additional_kwargs={}, response_metadata={'ResponseMetadata': {'RequestId': '32f0eecd-8df8-4852-84b3-e52e80ed57d7', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Thu, 27 Aug 2026 02:11:39 GMT', 'content-type': 'application/json', 'content-length': '431', 'connection': 'keep-alive', 'x-amzn-requestid': '32f0eecd-8df8-4852-84b3-e52e80ed57d7'}, 'RetryAttempts': 0}, 'stopReason': 'tool_use', 'metrics': {'latencyMs': [1989]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'}, id='lc_run--01a040fc-af26-73c3-a503-9ff02acbaba0-0', tool_calls=[{'name': 'get_temperature', 'args': {'city': '서울'}, 'id': 'tooluse_SL22z8TrJ4iLl2RC6K5L7i', 'type': 'tool_call'}], invalid_tool_calls=[], usage_metadata={'input_tokens': 765, 'output_tokens': 54, 'total_tokens': 819, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}), ToolMessage(content='서울: 3도', name='get_temperature', id='2747dd25-1cb2-41ed-856d-b4d31c2ed901', tool_call_id='tooluse_SL22z8TrJ4iLl2RC6K5L7i'), AIMessage(content=[{'type': 'tool_use', 'name': 'divide', 'input': {'a': 3, 'b': 100}, 'id': 'tooluse_IS5D7CIes08K33SkGCXiDY'}], additional_kwargs={}, response_metadata={'ResponseMetadata': {'RequestId': '31e97347-9d5d-4f80-a7e7-04dd2bc71423', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Thu, 27 Aug 2026 02:11:41 GMT', 'content-type': 'application/json', 'content-length': '420', 'connection': 'keep-alive', 'x-amzn-requestid': '31e97347-9d5d-4f80-a7e7-04dd2bc71423'}, 'RetryAttempts': 0}, 'stopReason': 'tool_use', 'metrics': {'latencyMs': [2320]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'}, id='lc_run--01a040fc-b969-7982-9a9e-a6a6e9db2951-0', tool_calls=[{'name': 'divide', 'args': {'a': 3, 'b': 100}, 'id': 'tooluse_IS5D7CIes08K33SkGCXiDY', 'type': 'tool_call'}], invalid_tool_calls=[], usage_metadata={'input_tokens': 838, 'output_tokens': 68, 'total_tokens': 906, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}}), ToolMessage(content='0.03', name='divide', id='35886fc1-90e2-49c9-aa14-e3dce6bf10f6', tool_call_id='tooluse_IS5D7CIes08K33SkGCXiDY'), AIMessage(content='서울의 현재 온도는 3도이고, 이를 100으로 나눈 값은 **0.03**입니다.', additional_kwargs={}, response_metadata={'ResponseMetadata': {'RequestId': '3682da99-4c94-4471-b665-12807ff86a5e', 'HTTPStatusCode': 200, 'HTTPHeaders': {'date': 'Thu, 27 Aug 2026 02:11:43 GMT', 'content-type': 'application/json', 'content-length': '403', 'connection': 'keep-alive', 'x-amzn-requestid': '3682da99-4c94-4471-b665-12807ff86a5e'}, 'RetryAttempts': 0}, 'stopReason': 'end_turn', 'metrics': {'latencyMs': [2097]}, 'model_provider': 'bedrock_converse', 'model_name': 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'}, id='lc_run--01a040fc-c348-7c13-9625-022592c415f4-0', tool_calls=[], invalid_tool_calls=[], usage_metadata={'input_tokens': 921, 'output_tokens': 43, 'total_tokens': 964, 'input_token_details': {'cache_creation': 0, 'cache_read': 0}})]
# 순서   타입         내용
# ----------------------------------------------------------------------
# 1    사용자        서울 온도를 100으로 나눈 값은?
# 2    도구요청       get_temperature args={"city": "서울"}
# 3    도구결과       [get_temperature] 서울: 3도
# 4    도구요청       divide args={"a": 3, "b": 100}
# 5    도구결과       [divide] 0.03
# 6    최종답변       서울의 현재 온도는 3도이고, 이를 100으로 나눈 값은 **0.03**입니다.