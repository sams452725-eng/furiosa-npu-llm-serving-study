# FuriosaAI RNGD NPU LLM 서빙 성능 실험 (furiosa-llm)

![NPU](https://img.shields.io/badge/NPU-FuriosaAI%20RNGD-6A1B9A)
![Serving](https://img.shields.io/badge/Serving-furiosa--llm%20(OpenAI%20compatible)-0A66C2)
![Model](https://img.shields.io/badge/Model-Qwen3--8B--FP8-FF6F00)
![LangChain](https://img.shields.io/badge/LangChain-ChatOpenAI-1C3C3C)
![Python](https://img.shields.io/badge/Python-3.11-3776AB)

FuriosaAI **RNGD NPU** 위에 `furiosa-llm`으로 LLM을 띄우고, LLMOps 관점에서 **지연시간(Latency)·TTFT·처리량(TPS/RPS)·KV Cache·Prefix Cache·스케줄링 옵션**을 직접 측정한 실험 코드입니다.
GPU가 아닌 NPU 환경에서 "모델을 띄우는 것"에서 끝나지 않고, **서빙 엔진의 동작 원리(Prefill/Decode, Continuous Batching)를 수치로 확인**하는 것이 목표였습니다.

---

## 1. 실험 환경

| 항목 | 내용 |
|---|---|
| 가속기 | FuriosaAI RNGD (`--devices npu:3`) |
| 서빙 엔진 | `furiosa-llm serve` (OpenAI 호환 `/v1` API, Prometheus `/metrics`) |
| 테스트 모델 | `furiosa-ai/Qwen3-8B-FP8` (주 실험), `Qwen3-4B-FP8`, `gpt-oss-20b`, `Meta-Llama-3.1-8B-Instruct-FP8-dynamic` 로딩 확인 |
| 클라이언트 | OpenAI Python SDK, LangChain `ChatOpenAI` (`base_url` 교체), `ThreadPoolExecutor` 동시 요청 |
| 옵션 | `--enable-overlap-scheduling`, `--enable-auto-tool-choice --tool-call-parser hermes` |

```bash
furiosa-llm serve furiosa-ai/Qwen3-8B-FP8 \
  --devices npu:3 --host 127.0.0.1 --port 8000 \
  --enable-overlap-scheduling \
  --enable-auto-tool-choice --tool-call-parser hermes
```

---

## 2. 폴더 구성

| 폴더 | 내용 |
|---|---|
| [`furiosa01/`](furiosa01) | 서버 기동·모델 확인, OpenAI SDK 추론, **Tool Calling**, LangChain 연동, TPS 측정, **스트리밍(SSE)** 응답, 공용 클라이언트 모듈화 |
| [`furiosa02/`](furiosa02) | Latency / **TTFT(Time To First Chunk)** / **Prefill vs Decode** 분리 측정, `usage_metadata` 기반 토큰 집계, **Continuous Batching**, **KV Cache 사용률**, **Prefix Cache 적중률**, 순차 vs 동시 요청, **RPS**, 동시성별 성능 곡선, **eager vs overlap scheduling** 비교, 다중 Tool 호출 |
| `kingkeras.py` | `get_llm()`(ChatOpenAI 래퍼), `run_once()`(지연·토큰 측정), `get_cache_metrics()`(`/metrics` 파싱: `furiosa_llm_prefix_cache_hits`, `furiosa_llm_prefix_cache_queries`, `furiosa_llm_kv_cache_usage_percent`) |

---

## 3. 주요 측정 결과 (Qwen3-8B-FP8, RNGD npu:3)

> 아래 수치는 각 스크립트 하단 주석에 기록한 **실측값**입니다. 프롬프트·토큰 수가 작은 단순 부하 테스트이므로 절대 성능이 아닌 **경향 파악용**입니다.

### 3-1. 동시 요청 수에 따른 처리량 곡선 (`f28_동시요청수별.py`, 16 요청 · max_tokens=100)

| 동시 요청(workers) | 전체 시간 | 평균 지연 | 요청 처리량 | Output TPS |
|---:|---:|---:|---:|---:|
| 1 | 17.41 s | 1.09 s | 0.92 req/s | 91.92 |
| 2 | 9.41 s | 1.18 s | 1.70 req/s | 170.01 |
| 3 | 7.15 s | 1.21 s | 2.24 req/s | 223.63 |
| 4 | 4.88 s | 1.22 s | 3.28 req/s | 327.94 |
| 8 | 2.76 s | 1.37 s | 5.81 req/s | **580.57** |

- 동시성 1 → 8에서 **Output TPS 약 6.3배** 증가, 평균 지연은 1.09s → 1.37s로 **약 26%만 증가**
- 요청을 모아 한 번에 디코딩하는 **Continuous Batching** 효과를 수치로 확인

### 3-2. 순차 vs 동시 요청 (`f25`, `f26`)

| 방식 | 요청 수 | 처리량 |
|---|---:|---:|
| 순차 | 8 | 0.918 req/s |
| 동시(4 workers) | 8 | 3.119 req/s (**약 3.4배**) |

### 3-3. eager vs overlap scheduling (`f30_overlap_eager2.py`, workers=8)

| 조건 | eager TPS | overlap TPS |
|---|---:|---:|
| 16 요청 · max_tokens=100 | 588.03 | 575.42 |
| 20 요청 · max_tokens=200 | 526.41 | 522.17 |
| 50 요청 · max_tokens=1000 | 561.67 | 559.49 |

- 현재 부하 패턴에서는 두 스케줄링 모드의 차이가 **오차 범위 수준**임을 확인 → 옵션은 실측 후 결정해야 한다는 근거 확보

### 3-4. 기타
- 단일 스트림 디코딩 TPS: 출력 1,000 토큰 / 10.8초 → **약 92.6 TPS** (`f17_tps.py`)
- 긴 입력(반복 프롬프트) 반복 호출 시 `/metrics`의 **Prefix Cache 적중률·KV Cache 사용률** 변화 관찰 (`f22`, `f23`)
- 스트리밍에서 **첫 청크까지의 시간(TTFT)** 과 전체 응답 시간을 분리해 Prefill/Decode 구간을 해석 (`f14`, `f15`)

---

## 4. 배운 점 (LLMOps 관점)

1. **TPS와 지연은 트레이드오프**: 동시성을 올리면 처리량은 크게 늘지만 개별 지연이 조금씩 늘어난다. 서비스 SLA(예: p95 지연)를 먼저 정하고 동시성을 정해야 한다.
2. **Prefill과 Decode는 다른 병목**: 입력이 길면 TTFT가, 출력이 길면 Decode 시간이 지배한다. 프롬프트 설계와 `max_tokens` 제한이 곧 비용·지연 최적화다.
3. **Prefix Cache는 RAG/에이전트에 유리**: 시스템 프롬프트·공통 컨텍스트를 앞에 고정하면 캐시 적중으로 Prefill을 줄일 수 있다.
4. **옵션은 실측으로 결정**: overlap scheduling처럼 "켜면 빨라질 것 같은" 옵션도 워크로드에 따라 효과가 없을 수 있다.
5. **OpenAI 호환 API의 이점**: `base_url`만 바꾸면 LangChain·LangGraph 코드를 NPU 서버에 그대로 붙일 수 있다 → 폐쇄망 온프레미스 LLM 서빙에 적합.

---

## 5. 관련 저장소
- Hybrid RAG + LangGraph LLMOps 플랫폼: [rag-agent-llmops](https://github.com/sams452725-eng/rag-agent-llmops)
- LoRA 논문 구현: [lora-paper-implementation](https://github.com/sams452725-eng/lora-paper-implementation)
- 학습 기록: [ai-engineering-study-log](https://github.com/sams452725-eng/ai-engineering-study-log)
