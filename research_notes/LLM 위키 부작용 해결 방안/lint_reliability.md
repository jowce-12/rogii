# LLM 기반 "Lint"(주기적 헬스체크)의 신뢰도와 신뢰할 수 있는 검증 설계 — Karpathy LLM Wiki 패턴 적용

> 작성일 2026-12-18. **주장 성격**: [측정] 실험·벤치마크 수치 / [제안] 저자·도구의 설계 제안 / [의견] 실무자 견해 / [벤더] 판매자·도구 제작자 자체 보고(독립 검증 없음).
> **열람 수준**: (PDF확인) arXiv 공식 GCS 미러에서 PDF를 받아 해당 수치를 본문·표에서 직접 대조 / (직접) gist.github.com·github.com 페이지를 직접 열람 / (검색발췌) 검색 도구가 뽑아준 발췌만 확인, 원문 미열람 / (2차) 원문이 아닌 요약·보도 수치.
> arXiv 링크는 정식 abs 주소로 적었고 실제 열람은 `storage.googleapis.com/arxiv-dataset` 미러의 PDF로 했다(arxiv.org, llm-aggrefact.github.io, anthropic.com 등은 이 세션에서 직접 열람 불가).
> 조사 대상 gist의 Lint 정의(직접): "Periodically, ask the LLM to health-check the wiki. Look for: contradictions between pages, stale claims that newer sources have superseded, orphan pages with no inbound links …" — [Karpathy gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

## 1. 근거 문서 대비 사실 일관성 검증의 정확도 (MiniCheck/LLM-AggreFact, SAFE, FActScore, SummaC, AlignScore, CoVe, SelfCheckGPT)

### Takeaway
근거 문서가 주어진 claim 검증의 정확도는 2024년 최고 ~75%(GPT-4 75.3, MiniCheck-FT5 74.7), 7B 전용 모델 77.4, 2026년 말 벤더 주장으로도 ~79.5% balanced accuracy다 — 4~5건 중 1건은 틀리는 판정기이고 데이터셋에 따라 59~86%로 출렁인다. 소형 전용 검증기는 GPT-4급 정확도를 400배 이상 싸게 내므로 병목은 비용이 아니라 정확도 상한과 도메인 전이 불안정성이다.

### Cited Findings
- [측정](PDF확인) MiniCheck(Tang·Laban·Durrett, EMNLP 2024; arXiv 2024-04) Table 2, LLM-AggreFact 평균 BAcc(임계값 튜닝 없음, 10개 데이터셋): GPT-4 75.3, **MiniCheck-FT5(770M) 74.7**, Claude-3 Opus 74.1, Mistral-Large 73.4, GPT-3.5 69.6, AlignScore 70.4, SummaC-ZS 67.9, SummaC-CV 62.1, QAFactEval 66.5. 데이터셋별 MiniCheck-FT5는 59.0(ExpertQA)~86.2(REVEAL)로 편차가 큼(ExpertQA는 전 모델이 56~60). 데이터셋별 임계값 튜닝 시 AlignScore 72.2, MiniCheck-FT5 75.1. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- [측정](PDF확인) 같은 논문 비용(13K 테스트셋 기준): MiniCheck-FT5 $0.24(GPU $0.8/h 환산) vs GPT-4 $107, Claude-3 Opus $165, GPT-3.5 $4.75 — "almost the same performance as GPT-4 but is more than 400 times cheaper". claim 분해를 붙인 GPT-4는 $212, 탈맥락화는 $161. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- [측정](PDF확인) 같은 논문 Table 5: claim 분해 후 집계 — GPT-4 75.6(+0.3), AlignScore 71.5(+1.1), MiniCheck-FT5 73.3(−1.4); 탈맥락화 — GPT-4 75.3(+0.0), MiniCheck-FT5 74.1(−0.6). 저자 결론: "claim decomposition is not needed in our settings … decontextualization doesn't help on our benchmark". — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- [측정](직접) MiniCheck README: 이후 LLM-AggreFact는 11개 데이터셋·29K 테스트로 확장. A6000 1장에서 29K 추론 약 30분(prefix caching 사용; 미사용 ~55분). 문장 단위 모델이므로 여러 문장 claim은 먼저 문장으로 나누라고 권고. — [MiniCheck GitHub](https://github.com/Liyan06/MiniCheck)
- [측정](PDF확인, 리더보드 인용 표) Bespoke-MiniCheck-7B 평균 77.4, Granite Guardian 3.3 76.5 — HalluGuard 논문이 공개 리더보드를 인용한 표. — [HalluGuard arXiv 2510.00880](https://arxiv.org/abs/2510.00880)
- [벤더](PDF확인) GauntletScore 프리프린트(2026-11): LLM-AggreFact 전체 테스트(29,320 claim, 11개 데이터셋)에서 79.51, "리더보드 최고 시스템과 통계적으로 구분 불가", 판정마다 저장된 답변·근거 구절로 추적 가능(auditable)하다는 것이 핵심 주장. 2026년 리더보드 상위 5개는 확률을 출력하는 "decision model"(Jev, Clef, Decider, d1-ultra, Nimble)이라고 기술. 저자는 제품을 파는 Genstrata의 창업자·주주이고 규칙·임계값은 dev split에서 정함. 후속 프리프린트 제목은 "…GauntletScore Sovereign Reaches 79.55". 독립 재현 없음. — [arXiv 2611.22027](https://arxiv.org/abs/2611.22027), [arXiv 2612.01008](https://arxiv.org/abs/2612.01008)
- [측정](PDF확인) SAFE(Wei 외, Google DeepMind, 2024-03): 응답을 개별 사실로 분해 → 사실별 Google 검색으로 다단계 검증. 16,011개 사실에서 크라우드 주석자와 72% 일치; 불일치 100건 표본에서 SAFE 정답 76%, 사람 정답 19%. 응답당 비용 $0.19(GPT-3.5-Turbo + Serper) vs 사람 $4.00 — 20배 이상 저렴. — [arXiv 2403.18802](https://arxiv.org/abs/2403.18802)
- [측정](PDF확인) 후속 독립 연구(BAFE 제안, 2025-05)의 재측정: 사람 주석 일치율 SAFE 84.48%·응답당 $0.493·28.7분, BAFE 89.31%·$0.067·7.17분(사실당 검색 1회로도 SAFE의 5회 검색을 상회). 프로토콜이 달라 SAFE 원 논문의 72%와 직접 비교 불가. — [arXiv 2505.23295](https://arxiv.org/abs/2505.23295)
- [측정](PDF확인) FActScore(Min 외, EMNLP 2023): ChatGPT 전기 생성 FActScore 58%. 검색+LLM 자동 추정기는 사람 평가 대비 Error Rate < 2% — 이는 시스템 수준 점수 추정 오차(ER)이며 개별 사실 판정 정확도가 아님(논문 부록 그림은 개별 판정의 micro 정확도와 ER이 크게 어긋날 수 있음을 예시). — [arXiv 2305.14251](https://arxiv.org/abs/2305.14251)
- [측정](PDF확인) SelfCheckGPT(Manakul 외, EMNLP 2023; 근거 문서 없이 재샘플링 일관성으로 탐지): WikiBio/GPT-3 문장 단위 NonFact AUC-PR — 무작위 72.96, SelfCheck-NLI 92.50, SelfCheck-Prompt 93.42. — [arXiv 2303.08896](https://arxiv.org/abs/2303.08896)
- [측정](PDF확인) Chain-of-Verification(Dhuliawala 외, Findings ACL 2024): 초안 → 검증 질문 → 초안을 보지 않고 독립 답변(factored) → 수정. Llama 65B 전기 생성 FActScore 55.9(few-shot) → 63.7(factored) → 71.4(factor+revise), +28%. 검증 답변 시 초안을 볼 수 없게 분리하면 같은 환각의 복사가 줄어든다는 것이 핵심 기제. — [arXiv 2309.11495](https://arxiv.org/abs/2309.11495)
- [측정](PDF확인, 초록 수준) "Verify with Caution"(Godbole·Jia, Findings ACL 2025): 최신 사실성 평가기 5종을 11개 데이터셋에서 재평가 — 평가기끼리 불일치하고 시스템 수준 오류율을 오판; 강하게 패러프레이즈된 출력과 소스의 먼 부분들을 끌어온 출력에 불리하게 편향; 새 도메인에서는 사람이 수동 검증하라고 권고. — [arXiv 2501.14883](https://arxiv.org/abs/2501.14883)
- [측정](PDF확인, 초록·서론 수준) "Do Automatic Factuality Metrics Measure Factuality?"(Ramprasad·Wallace, NeurIPS 2025): 추론이 필요한 사례에서 지표 성능 급락; SummaC·UniEval·AlignScore 등은 사실 개선보다 내용 보존적 편집에 더 민감; 내용 없는 문장을 덧붙이면 대부분의 지표 점수를 부풀릴 수 있음; 프롬프트형 ChatGPT-DA가 가장 강건하나 근거가 주어져도 내재(parametric) 지식에 기댈 수 있음. — [arXiv 2411.16638](https://arxiv.org/abs/2411.16638)
- [측정](PDF확인) FineSurE(Song 외, ACL 2024) 충실성: FRANK에서 GPT-4-turbo 문장 단위 bAcc 86.4%(요약 수준 Pearson 0.833, 시스템 순위 상관 0.950). 반면 오류 "유형" 맞히기는 평균 42.2%(무작위 14.3%). — [arXiv 2407.00908](https://arxiv.org/abs/2407.00908)

### Inferences
- 실측 상한(BAcc ~75–80%)에 기저율을 곱하면 lint의 오탐이 구조적으로 많다. 예시 계산(가정): 위키 claim의 5%만 실제 오류이고 민감도·특이도가 각 80%라면 "오류" 판정의 정밀도는 0.04/(0.04+0.19) ≈ 17%. gist 댓글의 "Every lint made at least one wrong claim"은 이 산술과 부합한다.
- 프런티어 LLM과 소형 검증기의 정확도 차는 ~1%p인데 비용 차는 400배 이상이므로, "전 claim을 싼 검증기로 1차 선별 → 걸린 것만 강한 모델·사람 재검"의 계단식 구성이 비용상 타당하다(설계 추론; 위키 lint에서 직접 측정된 것은 아님).
- LLM 판정기가 근거 대신 내재 지식에 기대는 경향(Ramprasad·Wallace)은 "소스가 바뀌었는데 위키 문장이 그럴듯해서 통과"하는 gist 댓글 사례의 기제 후보다.
- CoVe의 결과(검증 단계가 초안을 못 보게 분리해야 이득)는 lint 검증자를 작성 맥락과 분리하라는 3번 질문의 결론과 같은 방향이다.

### Gaps
- LLM-AggreFact 공식 리더보드 페이지를 직접 열지 못해 Claude·GPT 최신 프런티어 모델의 현재 BAcc는 미확인. 2026년 상위권 구성은 벤더 프리프린트의 서술뿐.
- SummaC·AlignScore는 MiniCheck 표의 베이스라인 수치만 확보(원 논문 미조사).
- LLM이 재서술·종합한 위키 페이지 대 raw 소스 검증 전용 벤치마크는 찾지 못함. 기존 수치는 요약·RAG·QA 데이터셋 기준.

## 2. 문서 내·문서 간 모순 탐지 성능 (ContraDoc, WikiContradict, 2025–2026 후속)

### Takeaway
"이 문서에 모순이 있나?"를 통째로 묻는 방식은 측정상 거의 쓸모없다: ContraDoc에서 GPT-4의 이진 판정은 정확도 53.8%·재현율 8.0%였고, 2026년 GPT-4o도 정확도 0.68·오탐률 0.40이다. 문서 간 모순은 더 어렵고(NLI 단독 정밀도 16%), 후보 쌍을 먼저 검색한 뒤 쌍별로 문맥과 함께 검증하는 2단계 구조만이 높은 F1(.84~.92)을 보고했다.

### Cited Findings
- [측정](PDF확인) ContraDoc(Li·Raheja·Kumar, NAACL 2024; 자기모순 문서 449건 + 음성 문서) Table 2 이진 판정: GPT-4 정확도 53.8%/정밀도 97.0%/**재현율 8.0%**/F1 15.6%; GPT-3.5 50.1/100/0.2/0.4; PaLM2 52.0/61.0/13.4/22.0; LLaMAv2 50.5/51.0/38.3/43.7. 저자: 전체 정확도 ~50%로 "near-random", 대부분 "No"라고 답함. — [arXiv 2311.09182](https://arxiv.org/abs/2311.09182)
- [측정](PDF확인) 같은 논문 Table 3·4·5: 모순이 있다고 알려주고 상위 5문장을 고르게 하면 증거 적중률(EHR) GPT-4 70.2%, PaLM2 48.2%, GPT-3.5 42.8%, LLaMAv2 20.4%(무작위 16%). Judge-then-Find — GPT-4 정밀도 88%·재현율 39%·오탐률 2.7%, 양성의 19.6%만 찾지만 찾은 것의 92.7%는 근거가 맞음; PaLM2·LLaMAv2는 "Yes" 편향으로 오탐률 37.6%·48.6%. 사람(문서 150건, 1인 주석) 대 GPT-4: 양성 실질 정확도 26.7% vs 34.7%, 사람 오탐률 6.7%. — [arXiv 2311.09182](https://arxiv.org/abs/2311.09182)
- [측정](PDF확인) 같은 논문 Table 6(GPT-4 top-k EHR): 유형별 Numeric 87.7%, Negation 85.1%, Factual 66.7%, 관점·의견 61.4%, 감정 50.0%; 문서 종류별 위키 82.0%, 뉴스 65.8%, 이야기 62.4%; 문서 길이에 따른 유의한 하락은 없음. — [arXiv 2311.09182](https://arxiv.org/abs/2311.09182)
- [측정](PDF확인) 2026-01 후속(Tan 외): ContraDoc에서 GPT-4o 직접 프롬프트 정확도 0.680, 정밀도 0.642, 재현율 0.763, F1 0.697, **오탐률(FPR) 0.399**, 증거 적중률 0.536. LLaMA3.2-90B는 0.681/0.704/0.616, FPR 0.254. self-criticism(S-cri) 변형은 GPT-4o 정밀도 0.815·FPR 0.144로 개선하지만 재현율은 0.67로 하락하고, 약한 모델(LLaMA3.2-90B)에서는 재현율이 0.267까지 붕괴. — [arXiv 2601.02627](https://arxiv.org/abs/2601.02627)
- [측정](PDF확인) WikiContradict(Hou 외, IBM; NeurIPS 2024 D&B; 위키백과 실제 모순 253건): 모순되는 두 구절을 함께 줬을 때 사람 채점 기준 "정답"(충돌을 올바로 반영) 비율이 GPT-4 10.4%, Llama-3-70b 43.8%, 대부분 "부분 정답"(GPT-4 81.3%). 자동 판정기(Llama-3-70b few-shot)는 정답 식별 F 80.4(GPT-4 판정기 82.5)이며, 두 답을 제시한 뒤 한쪽을 틀렸다고 단정하는 응답(Mistral-7b)을 정답으로 잘못 보는 과대평가 편향이 보고됨. — [arXiv 2406.13805](https://arxiv.org/abs/2406.13805)
- [측정](PDF확인) CLAIRE / WikiCollide(Semnani 외, Stanford; EMNLP 2025): 영어 위키백과 사실의 약 3.3% ± 1.7%가 코퍼스 내 다른 사실과 모순. WikiCollide 955개 사실 중 34.7% 비일관. 최고 완전 자동 시스템 AUROC 75.1%. 편집자 사용자 연구에서 CLAIRE 사용 시 같은 시간에 비일관성을 64.7% 더 발견. — [arXiv 2509.23233](https://arxiv.org/abs/2509.23233)
- [측정](PDF확인) RAG 문맥 검증 연구(Gokul 외, 2025-04; 합성 모순): 문서 쌍 간 모순은 비교적 쉬움(Llama-70B 기본 프롬프트 정확도 0.893, Claude-3 Sonnet CoT 0.831)이나 단일 문서 자기모순 탐지 정확도는 0.006~0.456. CoT는 일부 모델에 도움, 일부에는 방해. — [arXiv 2504.00180](https://arxiv.org/abs/2504.00180)
- [측정](PDF확인) LegalWiz/ContraGen(2025-10; 합성 법률 문서): 자기모순 — NLI 단독 재현율 81.6%·정밀도 37.3%, LLM 단독 정밀도 74.4%·재현율 76.3%, NLI 필터 + LLM 판정 하이브리드 정확도 92.0%·F1 89.5%. 문서 간(pairwise) — NLI 단독 재현율 66.7%·**정밀도 16.0%**, LLM 단독 F1 46.9%(모순 과다 예측), 하이브리드 정확도 89.5%·F1 70.9%. "we are far from solving cross-document contradiction". — [arXiv 2510.03418](https://arxiv.org/abs/2510.03418)
- [측정](PDF확인) CLASH(As Sami 외, 2026-11; 다문서 정책·계약 코퍼스, 실제 주석 사용): 1,700개 조항이면 150만 쌍 — 1단계에서 문맥 보강 임베딩 + 모순 인지 재순위로 후보 쌍 검색, 2단계에서 쌍별로 원문 문맥과 함께 검증. F1 .840~.921 vs **NLI와 문서 통째 프롬프트는 같은 조건에서 최대 .340**. 재현율 위주 LLM 선별 단계는 재현율 92~100%·정밀도 9~36%라 개별 재검증이 필수. 문맥 보강으로 검색 재현율 74%→98%. 공개 코퍼스에서 실제 모순 5건을 찾아 수동 확인. — [arXiv 2611.36774](https://arxiv.org/abs/2611.36774)
- [벤더·측정](직접) 실무 도구 Link의 자체 벤치마크(2026-09-26): 쓰기 시점 모순 플래그 — 단어 규칙만으로 수정 20건 중 17건 포착·216쌍 오탐 0; NLI 단독은 17/20 포착·216쌍 중 107건 오탐; 출시된 NLI 계층(주어 중복 30% 게이트)은 14/20 포착·오탐 0. — [Link RESULTS.md](https://github.com/gowtham0992/link/blob/main/benchmarks/RESULTS.md)
- [측정](직접) woliveiras 실험(Claude Code, 블로그 20편, 조건당 1회): 글 간(cross-post) 문제 9건 중 Opus 8건, Haiku 4건 발견; 단일 글 오류 13건은 두 모델 모두 9건. — [verification.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/results/verification.md)
- [측정](검색발췌) MAGIC(지식그래프 기반 문맥 간 충돌 벤치마크): 오픈·상용 모델 모두 충돌 탐지에 어려움, 다중 홉 추론 시 특히; ConfRAG(ACL 2026)는 실제 긴 웹 문서의 모순 인지 추론 벤치마크. — [arXiv 2507.21544](https://arxiv.org/abs/2507.21544), [ACL 2026](https://aclanthology.org/2026.acl-long.11/)

### Inferences
- Karpathy gist의 lint 지시("LLM에게 위키를 헬스체크시켜 모순을 찾게 하라")는 구조상 ContraDoc의 이진 판정·CLASH의 "문서 통째 프롬프트" 베이스라인에 해당하며, 이 방식의 실측치는 재현율 8%(보수적 모델) 또는 오탐률 40%(적극적 모델), 다문서에서는 F1 ≤ .34다. "모순 없음" 보고는 정보량이 거의 없다.
- 모순 탐지가 작동한 구성의 공통점: (1) 후보 쌍을 결정적·임베딩 검색으로 먼저 좁힘, (2) 재현율 위주 선별 후 쌍별 개별 재검증, (3) 검증 시 양쪽 원문 문맥 제공, (4) NLI와 LLM의 결합 또는 주어·엔티티 중복 게이트. 수치·부정 표현 모순은 잘 잡고(85~88%) 관점·감정 모순은 약하다(50~61%).
- 문서 간 모순에서는 모델 등급 차가 드러난다(Opus 8/9 vs Haiku 4/9; n=9 소표본). 단일 문서 오류에서는 차이가 없었다 → 싼 모델은 문서 내 검사, 강한 모델은 교차 검사에 배치할 근거.
- 모순을 찾아도 "어느 쪽이 맞는가"는 별개 문제다. WikiContradict에서 모델은 충돌을 드러내기보다 한쪽으로 뭉개는 경향(GPT-4 정답 10.4%)이 있으므로, lint 출력은 "두 값과 각 출처를 병기"(gist의 sassarini-marco 방식)하고 판정은 raw 소스 재확인이나 사람에게 넘기는 편이 안전하다.

### Gaps
- 개인·팀 마크다운 위키 규모에서 페이지 쌍 모순 탐지의 정밀도·재현율을 측정한 연구는 없음(가장 가까운 것이 CLASH의 정책 문서와 Link의 자체 벤치마크).
- "newer source가 대체한 stale claim" 탐지를 따로 측정한 벤치마크는 찾지 못함.
- CLASH는 2026-11 프리프린트로 독립 재현 미확인. LegalWiz·Gokul은 합성 모순 데이터.

## 3. LLM-as-judge의 알려진 편향과 "작성자와 다른/더 강한 검증자"의 효과

### Takeaway
자기 선호는 객관적으로 검증 가능한 기준에서도 실재한다(실패한 자기 출력을 "충족"으로 잘못 판정할 확률이 최대 50% 높음; 자기 출력 평균 +3.23%). 자기 오류 blind spot(64.5%)과 스타일 편향도 측정돼 있어 "위키를 쓴 세션·모델이 lint"하는 구성은 구조적으로 불리하다. 완화책 중 측정 근거가 있는 것은 판정자 앙상블, 맥락 분리(새 세션), 판정 전 추론이며, 효과는 유의하지만 작고(F1 24.6→28.6%) 리뷰 라운드 반복은 오히려 오탐을 62% 늘린다.

### Cited Findings
- [측정](PDF확인) Panickssery·Bowman·Feng(NeurIPS 2024; arXiv 2024-04): GPT-3.5·Llama 2를 미세조정해 자기 인식 능력을 바꾸면 자기 선호 강도가 선형 상관으로 따라 변함; GPT-4·Llama 2는 기본 상태에서도 자기 출력을 유의하게 식별. — [arXiv 2404.13076](https://arxiv.org/abs/2404.13076)
- [측정](PDF확인) Chen 외(v3 2025-12; 수학·사실 지식·코드처럼 정답이 있는 벤치마크): (1) 강한 모델의 자기 선호는 대체로 정당(실제로 더 나음), (2) 평가자가 생성자로서 틀렸을 때 해로운 자기 선호가 남고 **강한 모델일수록 틀렸을 때 더 심함** — "stronger models struggle more to recognize when they are wrong", (3) 판정 전 긴 CoT 등 추론 시간 확장이 해로운 편향을 줄임. — [arXiv 2504.03846](https://arxiv.org/abs/2504.03846)
- [측정](PDF확인) Pombal·Rei·Martins(2026-04; 루브릭 기반 평가): 프로그램으로 검증 가능한 IFEval 루브릭에서도, 생성자가 실패한 항목을 **자기 출력일 때 "충족"으로 잘못 표시할 확률이 최대 50% 높음**. 여러 판정자 앙상블이 완화하지만 완전히 없애지는 못함. 주관적 루브릭(HealthBench)에서는 모델 점수를 최대 10점 왜곡; 부정형 루브릭·극단적 길이의 루브릭이 특히 취약. — [arXiv 2604.06996](https://arxiv.org/abs/2604.06996)
- [측정](PDF확인) FACTS Grounding(Google DeepMind, 2025-01 논문): 자기 출력 선호를 줄이려고 서로 다른 3개 판정 모델을 사용; 실측으로 판정 모델이 자기 출력을 타 모델보다 평균 **+3.23%** 높게 평가. 부적격 판정은 세 판정자가 모두 동의할 때만. — [arXiv 2501.03200](https://arxiv.org/abs/2501.03200), [DeepMind 블로그](https://deepmind.google/discover/blog/facts-grounding-a-new-benchmark-for-evaluating-the-factuality-of-large-language-models/)
- [측정](PDF확인) Yang 외(2026-04; 20개 LLM, 품질이 같은 응답 쌍으로 자기 선호 분리 측정): 모델 능력이 높다고 자기 선호가 낮지 않음(무상관 또는 음의 상관). 평가를 여러 차원으로 구조화해 분해하면 자기 선호 평균 31.5% 감소. — [arXiv 2604.22891](https://arxiv.org/abs/2604.22891)
- [측정](PDF확인) "Judging the Judges"(Soumik, 독립 연구자, 2026-04; Claude Sonnet 4, Gemini 2.5 Pro/Flash, GPT-4o, Llama): 위치 편향은 5개 모델 모두 ≤ 0.04로 무시 가능(과거 연구와 반대), **스타일 편향이 지배적(0.76~0.92)**, 장황함 편향 0.20~0.76(짧은 응답 선호 방향). 자기 선호는 모델마다 방향이 다름(GPT-4o는 Claude 응답을 강하게 선호). 편향 완화 기법의 효과는 모델 의존적 — MT-Bench(n=400) 사람 일치율이 Claude에서만 유의하게 개선(+11.2%p, +7.2%p), GPT-4o·Llama·Gemini Flash는 +0.1~+3.8%p로 유의하지 않고 2개 구성은 악화(GPT-4o 위치 교환 −2.4%p). — [arXiv 2604.23178](https://arxiv.org/abs/2604.23178)
- [측정](PDF확인) Self-Correction Bench(Tsui, 2025-07; 단독 저자): 오픈소스 비추론 모델 14종 평균 64.5%가 자기 출력에 든 오류는 못 고치면서 같은 오류가 외부 입력으로 주어지면 고침. "Wait" 한 단어를 덧붙이면 blind spot 89.3% 감소; RL로 학습된 추론 모델에는 이 blind spot이 거의 없음. — [arXiv 2507.02778](https://arxiv.org/abs/2507.02778)
- [측정](PDF확인) Cross-Context Review(Song, 2026-03; 단독 저자, 전부 Claude Opus 4.6): 산출물 30개·주입 오류 150개·조건당 90회 리뷰. 제작 이력 없는 새 세션 리뷰 F1 28.6%(정밀도 31.5%·재현율 27.1%) vs 같은 세션 자기 리뷰 24.6%(p=0.008), 서브에이전트 리뷰 23.8%, 같은 세션 2회 리뷰 21.7%. 최선 조건에서도 산출물당 발견 4.5건 중 참 1.4·거짓 3.1. — [arXiv 2603.12123](https://arxiv.org/abs/2603.12123)
- [측정](PDF확인) 후속 "More Rounds, More Noise"(같은 저자): 단일 패스 교차 맥락 리뷰 F1 0.376(정밀도 0.297·재현율 0.529) vs 질의응답을 주고받는 다회차 0.303(정밀도 0.204·재현율 0.607) — 오탐이 산출물당 5.23→8.47건(+62%). — [arXiv 2603.16244](https://arxiv.org/abs/2603.16244)
- [측정](검색발췌) CALM "Justice or Prejudice?"(Ye 외, ICLR 2025): LLM 판정자 편향 12종(위치, 장황함 등)을 자동 교란으로 정량화. — [arXiv 2410.02736](https://arxiv.org/abs/2410.02736)
- [측정](직접) woliveiras 실험의 판정 설계: 보고된 문제를 섞고 실행 정체를 지운 뒤 제3의 모델(Claude Sonnet 5.5) 서브에이전트가 위키·실행 기록 없이 원문만 보고 블라인드 검증, 이후 저자 검토. 독립된 사람 주석자는 없고 오케스트레이터가 비교 대상 중 하나(Opus 5.5). — [llm-wiki-experiment README](https://github.com/woliveiras/llm-wiki-experiment)

### Inferences
- lint 검증자의 조건: (a) 위키를 쓴 세션의 맥락을 물려받지 않을 것[측정 근거: CCR, CoVe factored], (b) 가능하면 작성 모델과 다른 계열이거나 2~3개 판정자 앙상블[측정 근거: Pombal, FACTS — 단 편향을 "완화"할 뿐 제거하지 못함], (c) 판정 전에 근거를 적게 할 것[Chen의 CoT 결과], (d) 단일 패스로 끝낼 것[다회차는 오탐 +62%].
- "더 강한 모델로 검증하면 안전하다"는 가정은 근거가 약하다: 강한 모델일수록 틀렸을 때 자기 답을 고집하고(Chen), 능력과 자기 선호는 무상관(Yang)이다. 강한 모델의 이점이 측정된 곳은 문서 간 문제 탐지(Opus 8/9 vs Haiku 4/9)다.
- 최선 조건의 리뷰 정밀도가 ~0.30이라는 점은 lint 발견 사항을 "사실"이 아니라 "검토 후보"로 다뤄야 함을 뜻한다. 주입 오류 실험이라 실제 위키와 오류 분포가 다를 수 있으나 방향은 gist 댓글 경험과 일치한다.
- 스타일 편향이 지배적이라는 결과는 "잘 정리된 위키 문장이 투박한 raw 소스보다 믿을 만해 보이는" 위험을 시사한다. 판정 입력에서 위키 문장과 소스 구절을 같은 형식의 평문으로 정규화하는 것이 값싼 대비책이다(추론, 미측정).

### Gaps
- 근거 기반 사실 검증 과제에서 "작성 모델 ≠ 검증 모델"로 바꿨을 때 탐지 정확도가 얼마나 오르는지 직접 비교한 수치는 찾지 못함(확보된 것은 판정 편향 크기와 앙상블 완화 효과).
- Self-Correction Bench, Cross-Context Review, Judging the Judges는 단독 저자 프리프린트로 독립 재현 미확인. CCR은 단일 모델(Opus 4.6)·주입 오류 실험.

## 4. 누락(omission) 탐지: 일관성 검사가 누락을 놓치는 이유와 커버리지/재현율 측정법

### Takeaway
일관성 검사는 "위키에 쓰인 claim → 소스" 방향(정밀도)만 보므로 위키에 없는 내용은 검사 대상이 아니다. LLM은 원본과 편집본을 둘 다 줘도 빠진 부분을 잘 찾지 못한다(AbsenceBench 최고 F1 69.6%). 누락은 소스에서 keyfact/nugget 목록을 먼저 만들어 "있는지"를 대조하는 재현율 방식으로만 측정되며, 이 방식은 사람 keyfact 사용 시 요약 수준 상관 0.69, 자동 추출 시 0.57, 시스템 수준 순위 상관 0.9 이상이다.

### Cited Findings
- [측정](PDF확인) AbsenceBench(Fu 외, 2025-06; NeurIPS 2025 D&B): 원본과 편집본을 모두 주고 삭제된 조각을 찾게 함(숫자열·시·GitHub PR, 평균 5K 토큰). 최고 Claude-3.7-Sonnet F1 69.6%(표의 별표 변형; 기본 설정 66.9%). Needle-in-a-Haystack 대비 평균 56.9% 하락. 삭제 위치에 `<missing line>` 같은 placeholder를 넣으면 평균 35.7% 향상 — 저자 가설: 어텐션이 주목할 "빈자리" 토큰이 없기 때문. — [arXiv 2506.11440](https://arxiv.org/abs/2506.11440)
- [측정](직접) hallaai의 gist 댓글(2026-11-15): 1,914쪽(FinanceBench 공시 12건 등)·77문항. 점수 — 최고 파이프라인 0.89, 검색 없음 0.88, 위키+인용 소스 5쪽 0.79, 하이브리드 RAG 0.72, **위키만 0.64**. 위키만 쓴 답 77개 중 30개가 감점, 그중 25개가 "정보가 위키에 없음". 컴파일 1,914쪽 → 403페이지 약 $1(gemini-3.1-flash-lite). lint는 미구현. — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- [의견](직접) frankchu91(2026-12-06): "your questions are single-fact lookups where the failure is omission, not contradiction." — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- [측정 한계](직접) woliveiras 실험은 모델이 보고한 문제만 집계 — "Problems no model reported are not counted." 따라서 미보고(누락)는 실험 설계상 측정되지 않음. — [llm-wiki-experiment README](https://github.com/woliveiras/llm-wiki-experiment)
- [측정](PDF확인) FineSurE(Song 외, ACL 2024) 완전성(REALSumm, 요약 2,500건): 소스 keyfact 중 요약에 담긴 비율로 정의. 사람 keyfact 사용 시 요약 수준 Pearson 0.688·Spearman 0.677·시스템 순위 상관 0.949; **LLM 자동 추출 keyfact 사용 시 0.571·0.546·0.905**. 비교: G-Eval(GPT-4) 0.314, ROUGE-1 0.484, UniEval 0.134. keyfact별 포함 여부 판정의 사람 일치도 Krippendorff α 0.65(사람 주석자 간 α 0.66). — [arXiv 2407.00908](https://arxiv.org/abs/2407.00908)
- [측정](직접) FineSurE 저장소 예시 실행(REALSumm 10건, 예시용): 두 요약기의 완전성 45.5%·59.0%. — [FineSurE GitHub](https://github.com/DISL-Lab/FineSurE)
- [측정](PDF확인) 통화 요약 연구(Thulke 외, 2024-10): FineSurE 완전성은 통화 길이와 음의 상관 — 소스가 길수록 keyfact가 요약에서 빠질 확률 상승. — [arXiv 2410.18624](https://arxiv.org/abs/2410.18624)
- [측정](PDF확인) AutoNuggetizer(TREC 2024 RAG 트랙; Pradeep 외, 2025-04): 자동 nugget 평가와 수동 평가의 run 수준 Kendall τ 0.887(V_strict)·0.901(A_strict). 그러나 토픽×실행 조합 전체로는 0.297~0.438, 토픽별 평균 0.360~0.539 — "run-level rankings are well-preserved … per-topic correlations are quite low". nugget 배정만 자동화하면 토픽 수준 일치가 개선. — [arXiv 2504.15068](https://arxiv.org/abs/2504.15068)
- [제안](검색발췌) QAGS는 요약에서 질문을 만들어 소스로 대조(정밀도형); QuestEval(Scialom 외, EMNLP 2021)은 소스에서 만든 질문을 요약이 답할 수 있는지 보는 재현율 성분과 질문 중요도 가중기를 추가. — [arXiv 2103.12693](https://arxiv.org/abs/2103.12693)
- [측정](PDF확인) FActScore는 제목부터 "Factual Precision" 지표이고 SAFE·MiniCheck도 생성된 claim을 근거와 대조하는 방향 — 소스에 있으나 생성물에 없는 정보는 측정 대상이 아님. — [arXiv 2305.14251](https://arxiv.org/abs/2305.14251), [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)

### Inferences
- 누락은 lint가 아니라 ingest 단계의 문제다. ingest 때 소스별 keyfact 목록을 별도 산출물로 남기고, lint는 "각 항목이 어느 페이지에 담겼는가"를 대조하게 하면 부재 탐지(어려움, F1 ~67–70%)가 존재 확인(판정 일치도 α 0.65, 사람 수준)으로 바뀐다. AbsenceBench의 placeholder 효과(+35.7%)와 같은 원리다.
- 자동 커버리지 점수는 "위키 전체가 나아졌나 나빠졌나"(시스템 수준; 순위 상관 0.90~0.95, τ ~0.9)에는 믿을 만하고, 개별 페이지 판정(요약 수준 0.57~0.69, 토픽 수준 τ 0.3~0.5)에는 약하다. 따라서 추세 모니터링 지표로 쓰고, 개별 누락 수정은 소스 재조회·사람 확인으로 처리하는 것이 수치와 맞는다.
- keyfact 추출을 LLM에 맡기면 상관이 0.69→0.57로 떨어지고, 추출기가 빠뜨린 사실은 영영 보이지 않는다. 자주 쓰는 소스는 keyfact를 사람이 한 번 검토하거나, 숫자·표는 위키에 옮기지 않고 소스 파일을 링크하는 방식(gist의 gimalay)이 누락·변조 표면을 줄인다.
- hallaai의 수치(위키만 0.64 → 위키+인용 소스 0.79)는 누락의 가장 값싼 완화책이 "위키만으로 답하지 않고 위키가 가리키는 raw 소스를 함께 읽는 것"임을 시사한다(단일 실무자 벤치마크).
- 소스가 길수록 누락이 는다는 결과는 긴 소스를 한 번에 ingest하지 말고 절·장 단위로 나눠 각각 keyfact를 뽑으라는 근거다.

### Gaps
- LLM 위키 컴파일(여러 소스 → 종합 페이지)의 claim recall을 측정한 공개 벤치마크는 hallaai의 댓글 외에 찾지 못함.
- QAGS·QuestEval의 구체 상관 수치는 대조하지 않음(방법만 인용).

## 5. 신뢰할 수 있는 lint 파이프라인 설계: 무엇이 측정됐고 무엇이 권고일 뿐인가

### Takeaway
측정으로 뒷받침되는 것: 구조·신선도 검사를 결정적 스크립트로 분리하면 오탐이 0에 가깝다는 도구 제작자 보고, 문장 단위 검증이 과도한 원자 분해보다 낫거나 같다는 것, 모순은 후보 검색 → 쌍별 검증의 2단계가 통째 프롬프트를 크게 이긴다는 것, 사람+도구 협업이 탐지량을 64.7% 늘린다는 것, 반복 리뷰가 오탐을 늘린다는 것. 측정이 없는 것: 판정에 근거 인용을 강제했을 때의 정밀도 향상폭, 표본 감사의 적정 규모, report-only 대 auto-fix의 안전성 비교.

### Cited Findings
- [측정](직접) LLM lint 오보율에 가장 가까운 실측 — woliveiras 실험의 블라인드 검증: 4개 실행이 보고한 문제 후보 188건(중복 병합 후) 중 오류 25, 공백(gap) 87, **"문제 아님" 49, "확인 불가" 27**. 실행별 "문제 아님": Opus 6편 2/22, Haiku 6편 8/34, Opus 20편 22/97, Haiku 20편 21/83. (계산: 전체의 26%가 문제 아님, 14%가 확인 불가.) 조건당 1회 실행이라 분산 측정 없음; 후보에는 ingest 중 보고된 문제도 포함되며 대상은 원문 블로그 글의 문제. — [verification.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/results/verification.md)
- [측정·의견](직접) 같은 실험자의 gist 댓글(2026-12-11): "Every lint made at least one wrong claim." 대응: "I now require each lint finding to be marked as checked in the source or not." — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- [측정(n=1 일화)·벤더](직접) NDOTO-G(2026-12-03): 마크다운 위키와 doc.html 양쪽에서 사실 하나를 바꾼 테스트 — "The wiki's health check said everything was fine", 섹션별 해시 검사는 바뀐 섹션을 정확히 지목. 모델·시행 횟수 미기재, 댓글 작성자가 doc.html 제작자. doc.html은 섹션 inner bytes의 SHA-256을 저장하고 "A witness proves content consistency... It does not prove the content is true"라고 명시. — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f), [doc.html GitHub](https://github.com/NDOTO-G/doc.html)
- [벤더·측정](직접) gowtham0992의 결정적 lint(2026-11-24): "pages written before a raw file they rest on was edited", raw 파일이 사라진 소스 페이지, 없는 페이지 인용, 위키 페이지만 인용하는 페이지, 중복 개념을 검사. 자신의 23쪽 위키에서 16건 발견, "each confirmed by opening the files"(16/16). 본인 단서: "A small sample, so the precision claim stays modest." — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- [벤더·측정](직접) 같은 도구의 staleness 자체 벤치마크: 자체 문서 345개 참조에서 오탐 0; 공개 저장소 8곳 604개 참조에서 8건 발견·전부 참·오탐 0(2026-09-28); 심어둔 9건 중 9건 포착. 설계 원칙: "a false 'stale' flag trains people to ignore the flag". — [Link RESULTS.md](https://github.com/gowtham0992/link/blob/main/benchmarks/RESULTS.md)
- [제안](직접) CTISLES wiki-lint(의존성 없는 Python 1파일; "checks structure, not truth"): 오류 — frontmatter 없음/필수 필드(type, status, updated) 누락, `updated:` 형식 위반, 대상 없는 `[[link]]`, 동명 페이지, 인덱스에 없는 페이지, 대상 없는 인덱스 항목, 줄 수 한도 초과. 경고 — 인덱스에서만 링크된 고아 페이지, `updated:`가 N일(기본 60) 초과. 오류 시 exit 1(`--strict`면 경고 포함); 세션 종료 훅 실행 권장. 성능 수치 없음. — [wiki-lint GitHub](https://github.com/CTISLES/wiki-lint)
- [제안·의견](직접) 기타 gist 댓글: frankchu91 — 근접 중복을 슬러그 토큰 Jaccard ≥ 0.6·공유 토큰 2개 이상의 규칙으로 탐지, "exactly the kind of judgment call I was trying to take _out_ of the model's hands"; gimalay(약 1,200쪽 위키) — 숫자는 소스 파일(CSV/JSONL)에 두고 링크, 페이지에 "when it was last checked" 기록; sassarini-marco — 두 노트가 불일치하면 답변이 "gives both values and their sources". — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- [제안](검색발췌) 커뮤니티 구현 공통 패턴: 링크·고아·스키마·형식은 스크립트로, 모순·만료 claim은 LLM 계층으로 분리(llm-atomic-wiki의 `scripts/lint.sh`; IWE의 스키마 검증 — "schema checks shape, not truth"). 일부(karpathy-llm-wiki 스킬)는 lint에서 일부 auto-fix. — [IWE gist](https://gist.github.com/gimalay/6415b269dd9188060c4ea60ede5eb7bb), [llm-atomic-wiki](https://awesome.ecosyste.ms/projects/github.com%2Fcablate%2Fllm-atomic-wiki), [karpathy-llm-wiki 스킬](https://github.com/Astro-Han/karpathy-llm-wiki)
- [측정](PDF확인) claim 분해는 필수가 아님: MiniCheck에서 분해 후 집계가 MiniCheck-FT5를 −1.4, GPT-4를 +0.3 변화시키면서 GPT-4 비용을 $107→$212로 2배 늘림; 탈맥락화는 +0.0/−0.6. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- [측정](PDF확인) Decomposition Dilemmas(Hu·Long·Wang, 2024-11): 분해는 정확도 이득과 분해 오류가 넣는 잡음 사이의 trade-off — 하위 claim 수가 늘면 성능이 처음엔 오르다 떨어지고, 단순한 입력에서는 분해가 성능을 떨어뜨림. — [arXiv 2411.02400](https://arxiv.org/abs/2411.02400)
- [제안](검색발췌) 완전히 원자적인 사실은 맥락이 빠지면 엉뚱한 근거로 "참" 판정되는 귀속 오류를 낳아 중간 입도의 "molecular facts"를 제안(Gunjal·Durrett 2024); 분해와 탈맥락화는 상충(DnDScore 2024-12). — [arXiv 2406.20079](https://arxiv.org/abs/2406.20079), [arXiv 2412.13175](https://arxiv.org/abs/2412.13175)
- [측정](PDF확인) 모순 검사는 2단계가 통째 프롬프트를 압도: CLASH F1 .840~.921 vs 문서 통째 프롬프트·NLI ≤ .340; 재현율 위주 선별 단계의 정밀도는 9~36%. — [arXiv 2611.36774](https://arxiv.org/abs/2611.36774)
- [제안·벤더](검색발췌) 근거 인용 강제: Anthropic Citations(2025-01)는 문서를 문장 단위로 청킹해 응답이 특정 구절을 가리키게 함. 문서 스스로 "Check that each field has a value and at least one citation. The API doesn't guarantee either"라고 명시(출력 검증은 호출자 책임); Structured Outputs와 병용 불가. 고객사 Endex의 "소스 환각·서식 문제 10% → 0%"는 벤더 보고. — [Citations 문서](https://platform.claude.com/docs/en/build-with-claude/citations), [출시 공지](https://anthropic.com/news/introducing-citations-api)
- [측정](PDF확인) 근거를 대게 하면 신뢰 가능한 부분집합이 생김: ContraDoc에서 GPT-4가 근거와 함께 "Yes"라 한 경우 92.7%가 올바른 근거(단 양성의 19.6%만). ContraDoc 후속에서 자기비판 단계는 GPT-4o 정밀도를 0.642→0.815로 올리고 재현율을 0.763→0.67로 낮춤. — [arXiv 2311.09182](https://arxiv.org/abs/2311.09182), [arXiv 2601.02627](https://arxiv.org/abs/2601.02627)
- [측정](PDF확인) 사람 참여: CLAIRE 사용 편집자는 같은 시간에 비일관성을 64.7% 더 발견; Godbole·Jia는 새 도메인마다 지표 예측의 수동 검증을 권고. — [arXiv 2509.23233](https://arxiv.org/abs/2509.23233), [arXiv 2501.14883](https://arxiv.org/abs/2501.14883)
- [측정](PDF확인) 리뷰 라운드 반복은 오탐 +62%·정밀도 0.297→0.204. — [arXiv 2603.16244](https://arxiv.org/abs/2603.16244)

### Inferences
- 근거에서 도출되는 lint 배치 설계(종합 제안; 괄호는 근거 수준):
  1. **결정적 계층을 매 세션 종료 시 실행** — 깨진 링크, 고아, 인덱스 불일치, frontmatter 스키마, 페이지 작성 시점보다 나중에 수정된 raw 파일, 사라진 raw 파일, 위키만 인용하는 페이지, 이름 기반 중복. (도구 제작자 자체 보고로 오탐 ≈0, 소표본; 독립 검증 없음)
  2. **변경 감지는 해시로** — raw 소스와 페이지 섹션의 콘텐츠 해시를 기록해 "무엇이 바뀌었나"를 LLM에 묻지 않는다. (n=1 일화 + 원리상 자명)
  3. **의미 검증은 해시가 좁혀준 범위에만, 문장 단위로** — 변경된 소스에 기대는 페이지의 문장을 raw 소스 구절과 대조. 과도한 원자 분해는 비용만 늘린다. (MiniCheck·Decomposition Dilemmas 측정)
  4. **모순은 2단계** — 같은 엔티티·주어를 공유하는 문장 쌍을 임베딩/규칙으로 뽑고, 쌍별로 양쪽 원문 맥락을 줘서 검증. "위키 전체를 읽고 모순을 찾아라"는 쓰지 않는다. (CLASH·LegalWiz·Link 측정)
  5. **판정은 raw 소스 인용을 포함하고 인용 문자열의 실재를 코드로 확인**, 근거가 없으면 "unchecked"로 표시하고 별도 취급. (woliveiras 관행 + ContraDoc의 92.7%; 인용 강제 자체의 효과 크기는 미측정)
  6. **검증자는 새 세션, 가능하면 다른 계열 모델 또는 소규모 앙상블, 단일 패스.** (CCR·Pombal·FACTS 측정; 효과는 유의하나 작음)
  7. **report-only 기본, 사람이 승인한 것만 수정**; lint 결과별 확정/기각을 log.md에 남겨 범주별 정밀도를 추적하고 정밀도가 낮은 범주는 끄거나 고친다. (원칙은 의견; 추적의 효과는 미측정)
  8. **누락은 별도의 커버리지 지표로** (4번 질문).
- 1·2는 "구조와 변경 여부"만 보증하고 참·거짓은 보증하지 않는다(wiki-lint, doc.html, IWE 모두 스스로 명시). 결정적 계층 통과를 "위키가 옳다"로 읽으면 안 된다.
- woliveiras 수치(후보의 ~26%가 문제 아님, ~14%가 확인 불가)는 lint 리포트의 약 40%가 조치 불가능할 수 있음을 뜻한다. 리포트를 사람이 읽는 비용을 생각하면 "확인 가능 여부" 표기와 범주별 정밀도 추적은 실질 가치가 있다.
- 정밀도와 재현율은 한 프롬프트로 동시에 못 얻는다(GPT-4: 정밀도 97%·재현율 8% / GPT-4o: 재현율 76%·오탐률 40%). 따라서 "재현율 위주 선별 → 근거 요구 재검증"의 두 단계로 나누는 것이 여러 연구에서 반복되는 해법이다.

### Gaps
- 판정에 근거 인용을 강제했을 때 lint 정밀도가 얼마나 오르는지 통제 비교한 측정은 없음(관행·벤더 보고·간접 증거만).
- 표본 기반 감사(매 배치 N개 claim을 사람이 확인)의 적정 표본 크기·주기에 관한 실증 연구는 찾지 못함.
- report-only 대 auto-fix의 비교 측정, LLM이 lint 결과를 자동 반영할 때의 오류 누적률 자료 없음.
- woliveiras 블로그 본문, doc.html의 evidence 문서는 열지 못함(GitHub README·verification.md·gist 댓글만 확인).

## 6. 오프라인/배치 메모리 통합(sleep-time compute, Letta, LightMem 등)의 효과와 비용

### Takeaway
배치 정리가 "정확도를 올린다"는 근거는 조건부이고 약하다. Sleep-time compute는 질의가 맥락에서 예측 가능하고 맥락당 질의가 많을 때 테스트 시 연산을 ~5배 줄이지만(테스트 시 토큰을 10배 비싸게 가정), LightMem의 표에서는 오프라인 통합 후 정확도가 6개 설정 중 4개에서 오히려 낮아졌다. 이득의 실체는 지연·토큰 절감과 "실시간 하드 업데이트의 비가역적 정보 손실 회피"이며, 비실시간 작업이라 배치 API 50% 할인과 캐시 읽기 ~0.1배가 중첩 적용된다.

### Cited Findings
- [측정](PDF확인) Sleep-time Compute(Lin 외, Letta·UC Berkeley, 2025-04): Stateful GSM-Symbolic·Stateful AIME에서 같은 정확도에 필요한 테스트 시 연산 ~5배 감소; sleep-time 연산을 늘리면 정확도 최대 +13%·+18%; 맥락당 질의 10개일 때 질의당 평균 비용 최대 2.5배 감소. 비용 모델은 지연 최적화 추론이 약 10배 비싸다는 가정(t = 10)을 둠. — [arXiv 2504.13171](https://arxiv.org/abs/2504.13171)
- [측정](검색발췌) 같은 논문의 한계: 맥락당 질의가 적으면 총비용상 불리; 질의가 맥락에서 예측 가능할수록 이득 확대; 에이전트 코딩 사례(SWE-Features)는 낮은 테스트 예산에서만 우위, 높은 예산에서는 표준 방식이 더 나음. — [arXiv 2504.13171](https://arxiv.org/abs/2504.13171), [Letta 블로그](https://letta.com/blog/sleep-time-compute)
- [측정(저자 보고)](PDF확인) LightMem(Fang 외, 저장대; ICLR 2026) 초록: LongMemEval·LoCoMo에서 GPT·Qwen 백본으로 QA 정확도 최대 +7.7% / +29.3%, 총 토큰 최대 38배 / 20.9배 감소, API 호출 최대 30배 / 55.5배 감소; 온라인 구간만 보면 토큰 106배/117배·호출 159배/310배 감소. — [arXiv 2510.18866](https://arxiv.org/abs/2510.18866)
- [측정](PDF확인 — 표 해석은 본 조사자의 독해) LightMem Table 2(LongMemEval-S)는 설정마다 "온라인 soft update 직후" 행과 "오프라인 업데이트(OP-update) 후" 행을 따로 싣는다. 정확도: GPT-4o-mini 64.29→64.69, **67.78→65.39, 68.64→67.07**; Qwen3-30B 61.95→62.34, **70.20→65.14, 68.69→67.34** — 6개 중 4개에서 오프라인 업데이트 후 하락(최대 −5.06%p), 2개에서 +0.4%p. 오프라인 업데이트의 추가 비용은 설정당 약 47~119k 토큰·70~176 호출. — [arXiv 2510.18866](https://arxiv.org/abs/2510.18866)
- [제안](PDF확인) LightMem §5.6의 논거: LLM은 실시간 업데이트에서 "관련은 있지만 모순은 아닌 두 정보를 충돌로 오해해 이전 항목을 삭제"하여 비가역적 손실을 낼 수 있으므로, 테스트 시에는 추가만(soft update) 하고 통합은 오프라인으로 미룬다(사례: "도쿄 여행 계획" + "교토행 기차 문의" → 하드 업데이트는 "교토 여행"으로 덮어써 도쿄 맥락 소실). — [arXiv 2510.18866](https://arxiv.org/abs/2510.18866)
- [측정 한계](직접) LightMem 저장소: offline 업데이트는 "batch or scheduled updates to save cost and aggregate changes"이며 현재 유일하게 완전 지원되는 모드(online은 미구현). 정확도 판정도 LLM judge(gpt-4o-mini 등). — [LightMem GitHub](https://github.com/zjunlp/LightMem)
- [벤더·의견](검색발췌) Letta sleep-time agents: 주 에이전트와 메모리를 공유하며 백그라운드에서 비동기로 메모리를 수정; 두 에이전트에 다른 모델 지정 가능; 공식 문서는 "experimental and may be unstable". 커뮤니티 가이드(비공식): 통합은 싼 모델로 충분, 예시 빈도 5메시지마다, 중복 제거는 매 실행·가벼운 통합은 세션 종료 시·전체 재구성은 주 1회. 비용·정확도 수치 없음. — [Letta 문서](https://docs.letta.com/guides/agents/architectures/sleeptime/index.md), [Letta 포럼 가이드](https://forum.letta.com/t/sleeptime-agents-for-memory-consolidation-best-practices-guide/154)
- [벤더](2차 — Anthropic 원문 미열람) Anthropic "The components of agent memory"(보도 기준 2026-11-06): 세션 사이에 로그를 검토해 잘못된 메모를 고치고 위키형 지식을 만드는 "dreaming". 128회 dreaming 세션(Opus 5 에이전트) 후 평가 질문 25개의 채점 기준 충족률 13% → 48%; 기준을 단일 문서에서 찾을 수 있는 과제에서는 텍스트 검색 대비 뚜렷한 이득 없음. 자체 평가·소규모 질문 세트·외부 재현 없음. 잘못된 메모는 모든 세션에 실려 간다는 경고 포함. — [Anthropic 게시](https://anthropic.com/engineering/components-of-agent-memory), [The New Stack 보도](https://thenewstack.io/anthropic-agent-memory-dreaming/)
- [벤더 가격](검색발췌; Claude API 번들 참조 문서와 일치) Anthropic Message Batches API: 모든 사용량이 표준 가격의 50%. 프롬프트 캐싱 — 5분 캐시 쓰기 1.25배, 1시간 쓰기 2배, 캐시 읽기 표준 0.1배(최신 모델 일부는 더 낮음 — 라이브 가격표 확인 필요). 5분 쓰기는 읽기 1회, 1시간 쓰기는 읽기 2회로 손익분기. 캐싱 배수는 Batch 할인과 중첩. 공유 맥락이 있는 배치에는 1시간 캐시 권고. — [Batch processing 문서](https://platform.claude.com/docs/en/build-with-claude/batch-processing), [Pricing 문서](https://platform.claude.com/docs/en/about-claude/pricing)
- [측정](PDF확인·직접) 검증기 비용 참고: MiniCheck-FT5는 13K claim을 $0.24에, 29K claim을 GPU 1장 30분에 처리. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774), [MiniCheck GitHub](https://github.com/Liyan06/MiniCheck)
- [측정](직접) 위키 경제성 실무 수치: 1,914쪽 → 403페이지 컴파일 약 $1(gemini-3.1-flash-lite); 블로그 20편 기준 위키 답변 토큰은 전량 읽기의 29%(Opus), ingest 비용 회수 ~12문항. — [gist 댓글(hallaai, woliveiras)](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

### Inferences
- "배치로 주기 정리하면 지식이 더 정확해진다"는 주장은 확보된 측정으로 뒷받침되지 않는다. LightMem의 자체 표에서 오프라인 통합은 정확도를 대체로 약간 깎고, 이득은 비용·지연에 있다. 배치 통합은 LLM의 재작성이므로 2·3·5번 질문의 검증 문제(오탐에 의한 잘못된 병합·삭제)를 그대로 물려받는다.
- 그래도 오프라인으로 미루는 설계가 타당한 이유는 "추가만 하고(append-only) 원본을 보존하면 통합 실수가 되돌릴 수 있는 실수가 된다"는 점이다. 이는 Karpathy 패턴의 불변 raw 소스 + append-only log.md와 같은 원리이며, lint/통합이 페이지를 고칠 때도 이전 버전(git)과 raw 소스가 남아 있어야 한다.
- sleep-time compute의 조건(질의 예측 가능성, 맥락당 질의 수)은 위키에도 적용된다: 자주 조회되는 페이지의 사전 정리는 이득, 거의 읽히지 않는 페이지까지 매번 재정리하는 것은 총비용상 손해일 수 있다 → 조회 빈도·변경 해시로 배치 대상을 제한.
- 비용 구조상 lint는 Batch 50% 할인 대상이고 공통 프리픽스(스키마·lint 지침·index.md)를 1시간 캐시로 공유하면 입력 단가가 더 내려간다. 비용 절감을 이유로 작성 모델과 같은 싼 모델로 자기 검증할 필요는 약하다(가격 구조에서의 추론).

### Gaps
- Letta sleep-time agent의 실제 토큰 비용·정확도 효과에 대한 공식 수치는 찾지 못함.
- Anthropic 원문을 열지 못해 13%→48%와 게시일은 2차 보도 기준(보도 간 날짜 불일치 있음).
- LightMem의 LoCoMo 표는 오프라인 업데이트 전후를 한 행으로 합쳐 싣고 있어 전후 비교는 LongMemEval-S 표에서만 가능했음. 하락의 원인 분석은 논문에서 찾지 못함.
- 주기적 재작성이 누적시키는 정보 손실·drift를 장기간(수십 회 통합) 측정한 연구는 이번 범위에서 확보하지 못함.
