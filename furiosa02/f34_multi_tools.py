from kingkeras import get_llm
from langchain_core.tools import tool

#1. 함수 정의
@tool
def add(a:int, b:int) -> int:
    ''' 두 정수를 더합니다.'''
    return a+b

@tool
def multiply(a:int, b:int) -> int:
    ''' 두 정수를 곱합니다.'''
    return a*b

@tool
def subtract(a:int, b:int) -> int:
    ''' 두 정수를 뺍합니다.'''
    return a-b

#2. 도구 목록
tools=[add, multiply, subtract]

tool_map={tool.name: tool for tool in tools}
print('='*100)

# print(tool_map)
# {'add': StructuredTool(name='add', description='두 정수를 더합니다.', args_schema=<class 'langchain_core.utils.pydantic.add'>, func=<function add at 0x75430dbd6840>)
# 'multiply': StructuredTool(name='multiply', description='두 정수를 곱합니다.', args_schema=<class 'langchain_core.utils.pydantic.multiply'>, func=<function multiply at 0x75430dbd68e0>),
# 'subtract': StructuredTool(name='subtract', description='두 정수를 뺍합니다.', args_schema=<class 'langchain_core.utils.pydantic.subtract'>, func=<function subtract at 0x75430dbd6980>)}

# print(tool_map['add'])
# name='add' description='두 정수를 더합니다.' args_schema=<class 'langchain_core.utils.pydantic.add'> func=<function add at 0x78cf0af6a840>

#3. llm + 도구연결
llm=get_llm(max_tokens=300)
llm_with_tools=llm.bind_tools(tools)

#4. 프롬프트
questions=[
    '15와 27을 더해줘.',
    '12와 8을 곱해줘.',
    '200에서 150을 빼줘.',
]

# Tool Calling + 도구실행
for question in questions:
    response=llm_with_tools.invoke(question)

    print('\n질문:', question)

    for call in response.tool_calls:
        print('선택한 도구:', call['name'])      # llm이 선택한 tool의 name이 나온다.
        print('매개 변수:', call['args'])

        result=tool_map[call['name']].invoke(call['args'])
        print('실행 결과:', result)

# 질문: 15와 27을 더해줘.
# 선택한 도구: add
# 매개 변수: {'a': 15, 'b': 27}
# 실행 결과: 42

# 질문: 12와 8을 곱해줘.
# 선택한 도구: multiply
# 매개 변수: {'a': 12, 'b': 8}
# 실행 결과: 96

# 질문: 200에서 150을 빼줘.
# 선택한 도구: subtract
# 매개 변수: {'a': 200, 'b': 150}
# 실행 결과: 50