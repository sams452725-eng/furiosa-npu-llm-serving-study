from kingkeras import get_llm
from langchain_core.tools import tool

#1. 도구 정의
@tool
def add(aaa:int,bbb:int) -> int:
    '''두 정수를 더합니다.'''
    return aaa + bbb

print(add.name)     # 함수명
print(add.description)  #add 함수의 주석
print(add.args)

#2. llm 생성
llm = get_llm(max_tokens=200)

#3. 도구 등록
llm_with_tools = llm.bind_tools([add])

#4. 질문
response = llm_with_tools.invoke(
    '237341과 31321을 add로 더해줘.'
)

#5. 결과 확인
print('일반 응답:', response.content)
# 일반 응답: <think>
# Okay, the user wants to add 237341 and 31321 using the add function.
# Let me check the function parameters. The function requires two integers, aaa and bbb.
# I need to make sure both numbers are integers, which they are.
# So I'll call the add function with aaa as 237341 and bbb as 31321.
# The result should be their sum. Let me format the tool call correctly in JSON within the XML tags.</think>
print('='*100)
print('Tool calls:', response.tool_calls)
# Tool calls: [{'name': 'add', 'args': {'aaa': 237341, 'bbb': 31321}, 'id': 'call-1334add110014e8383c29f5b1d8d58b3', 'type': 'tool_call'}]
print('메타 데이터:', response.response_metadata)
# 메타 데이터:
# {'token_usage': {'completion_tokens': 145, 'prompt_tokens': 177, 'total_tokens': 322, 'completion_tokens_details':
# {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details':
# {'audio_tokens': 0, 'cache_write_tokens': None, 'cached_tokens': 176}},
# 'model_provider': 'openai', 'model_name': 'furiosa-ai/Qwen3-8B-FP8', 'system_fingerprint': None,
# 'id': 'chat-7e71909f2ae44efe89f478046140cd44', 'finish_reason': 'tool_calls', 'logprobs': None}