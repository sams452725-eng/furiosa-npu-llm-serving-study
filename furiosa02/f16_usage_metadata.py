from kingkeras import get_llm

llm=get_llm(max_tokens=1000)


response=llm.invoke('NPU란 무엇인가')

print(response.content)
print('='*100)
print(response.usage_metadata)

