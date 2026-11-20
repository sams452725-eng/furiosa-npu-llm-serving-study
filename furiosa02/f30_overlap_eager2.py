# 동시요청수별 성능 비교
"""
furiosa-llm serve furiosa-ai/Qwen3-8B-FP8 \
--devices npu:3 \
--host 127.0.0.1 \
--port 8000
"""

import time
import statistics
from kingkeras import get_llm
from concurrent.futures import ThreadPoolExecutor

llm=get_llm(max_tokens=1000)

prompts=[
    f'NPU 추론 최적화 방법 {i}번을 설명해줘.'
    for i in range(50)
]

def ask(prompt):
    start=time.perf_counter()
    response=llm.invoke(prompt)
    elapsed=time.perf_counter()-start

    usage=response.usage_metadata or {}
    tokens=usage.get('output_tokens',0)

    return elapsed,tokens

for workers in [1,2,3,4,8]:

    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results=list(executor.map(ask,prompts))
    total_time=time.perf_counter()-start

    latencies=[r[0] for r in results]
    total_tokens=sum(r[1] for r in results)

    print(f'\n====== Workers:{workers} ======')

    print('전체 시간:', round(total_time,2),'초')
    print('평균 지연:', round(statistics.mean(latencies),2),'초')
    print('요청 처리량:', round(len(results)/total_time, 2), 'req/s')
    print('Output TPS:', round(total_tokens/total_time, 2))

print()

# eager_mode
# ====== Workers:8 ======(max_tokens=100,range(16))
# 전체 시간: 2.72 초
# 평균 지연: 1.36 초
# 요청 처리량: 5.88 req/s
# Output TPS: 588.03

# ====== Workers:8 ======(max_tokens=200,range(20))
# 전체 시간: 7.6 초
# 평균 지연: 2.56 초
# 요청 처리량: 2.63 req/s
# Output TPS: 526.41

# ====== Workers:8 ======(max_tokens=1000,range(50))
# 전체 시간: 88.35 초
# 평균 지연: 13.0 초
# 요청 처리량: 0.57 req/s
# Output TPS: 561.67



# overlap_mode
# ====== Workers:8 ======(max_tokens=100,range(16))
# 전체 시간: 2.78 초
# 평균 지연: 1.39 초
# 요청 처리량: 5.75 req/s
# Output TPS: 575.42

# ====== Workers:8 ======(max_tokens=200,range(20))
# 전체 시간: 7.66 초
# 평균 지연: 2.58 초
# 요청 처리량: 2.61 req/s
# Output TPS: 522.17

# ====== Workers:8 ======(max_tokens=1000,range(50))
# 전체 시간: 89.18 초
# 평균 지연: 12.87 초
# 요청 처리량: 0.56 req/s
# Output TPS: 559.49