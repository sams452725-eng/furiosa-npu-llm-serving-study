from a_kingkeras import get_llm      #a_kingkeras.py를 package로 쓸려면 같은 폴더 안에 있어야한다.

llm = get_llm(
    max_tokens=1000,
    temperature=0.9,
    top_p=1,
)

response = llm.invoke('NPU와 GPU의 차이점을 설명해줘.')
print(response.content)
