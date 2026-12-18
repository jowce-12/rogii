# LLM 위키의 오래된 지식·모순·중복 페이지·조용한 덮어쓰기 관리 (Karpathy "LLM Wiki" 패턴 적용)

> **접근 방식과 검증 수준 (먼저 읽을 것)** — 조사일 2026-12-18.
> - `arxiv.org`, `aclanthology.org`는 WebFetch에서 DNS 차단. 대신 arXiv 공식 GCS 미러(`storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/{YYMM}/{id}v{n}.pdf`)에서 PDF 34편을 내려받아 `pdftotext`로 본문을 읽고 핵심 수치를 대조했다. 링크는 정식 arXiv 주소로 적었다.
> - 접근 표식: **〔원문 확인〕** PDF 본문에서 해당 문장·표를 직접 확인 / **〔검색 발췌〕** WebSearch가 그 페이지에서 뽑아 준 발췌만 봄(전문 미열람 — arXiv 외 웹페이지 전부가 여기에 해당) / **〔2차 요약〕** 제3자 요약 글 경유.
> - 근거 종류: **[측정]** 실험 수치 / **[측정·자체보고]** 저자·벤더가 자기 시스템을 잰 수치 / **[제안]** 설계·메커니즘 / **[의견]** 실무자 견해 / **[관행]** 문서화된 조직 관행.
> - 2026년 하반기 arXiv 프리프린트는 대부분 동료심사 전이다. 일부는 arXiv ID의 연월과 PDF 스탬프 날짜가 어긋난다(2611.17338 → "30 Aug 2026", 2612.15556 → "2 Sep 2026"). 날짜는 PDF 스탬프 기준으로 적었다.
> - 미러에서 404였던 것: arXiv 2612.25673 (검색 발췌로만 인용).

## 1. 에이전트 메모리 시스템은 대체된(superseded) 사실을 어떻게 다루고, 지식 갱신·시간 추론 벤치마크에서 몇 점을 받는가? 어떤 접근이 가장 잘 뒷받침되는가?

### Takeaway
가장 잘 뒷받침되는 것은 "**이력은 보존하되 현재값을 명시적으로 지정하고, 대체된 값은 기본 검색 경로에서 뺀다**"이다: 무효 표시 없는 append-only는 '메모리 없음'보다도 나빠질 수 있고(0.210 vs 0.309), 반대로 완전 삭제는 과거 시점 질문을 전부 잃는다(삭제 방식이 lookback 문항에서 1:10으로 패배). 그리고 단순 지식 갱신은 이미 포화(94~96%)인 반면 **갱신이 파생 내용으로 전파되는 문제는 전 시스템이 바닥**(Cascade 평균 3%)이며, 이 벤치마크에서 직접 평가된 Karpathy Wiki 구현은 전체 0.10으로 최하위권이었다.

### Cited Findings

**Zep / Graphiti — bi-temporal 엣지 무효화 (arXiv 2025-01-20, 벤더 논문)**
- [제안]〔원문 확인〕 4개의 타임스탬프: `t′_created`, `t′_expired` ∈ T′(시스템에 사실이 생성·무효화된 트랜잭션 시간), `t_valid`, `t_invalid` ∈ T(사실이 실제로 참이었던 기간). "When the system identifies temporally overlapping contradictions, it invalidates the affected edges by setting their t_invalid to the t_valid of the invalidating edge. Following the transactional timeline T′, Graphiti consistently prioritizes new information when determining edge invalidation." 즉 삭제가 아니라 유효 종료 시각 기록 + **새 정보 우선**. episode 서브그래프는 "non-lossy data store" — [Zep 논문, arXiv 2501.13956](https://arxiv.org/abs/2501.13956)
- [측정·자체보고]〔원문 확인〕 LongMemEval_s (Table 2): full-context gpt-4o-mini 55.4% → Zep 63.8%; full-context gpt-4o 60.2% → Zep 71.2% (초록의 "18.5%"는 상대 향상률). 컨텍스트 115k → 1.6k 토큰, 지연 28.9s → 2.58s(gpt-4o). 유형별(Table 3, full-context → Zep): temporal-reasoning 36.5→54.1(mini), 45.1→62.4(4o); **knowledge-update 76.9→74.4(mini, 하락), 78.2→83.3(4o)**; single-session-assistant 81.8→75.0(mini), 94.6→80.4(4o, 상대 −17.7%); multi-session 40.6→47.4, 44.3→57.9 — [Zep 논문](https://arxiv.org/abs/2501.13956)
- [의견]〔2차 요약〕 벤더가 자기 시스템을 잰 연구라는 지적 — [lhl/agentic-memory 분석](https://github.com/lhl/agentic-memory/blob/main/ANALYSIS-arxiv-2501.13956-zep.md)
- [측정]〔원문 확인〕 독립 벤치마크(MemoryAgentBench, 아래)에서 Zep은 충돌 해결 싱글홉 7.0%로 최하위권 — [MemoryAgentBench, arXiv 2507.05257v3](https://arxiv.org/abs/2507.05257)

**Mem0 — ADD/UPDATE/DELETE/NOOP (2025-04) → ADD-only (2026-04)**
- [제안]〔원문 확인〕 갱신 단계에서 LLM이 후보 사실마다 연산을 고른다: "ADD for creation of new memories when no semantically equivalent memory exists; UPDATE for augmentation of existing memories with complementary information; DELETE for removal of memories contradicted by new information; and NOOP". 그래프 변형 Mem0g는 다르게 처리: "An LLM-based update resolver determines if certain relationships should be obsolete, **marking them as invalid rather than physically removing them** to enable temporal reasoning." — [Mem0 논문, arXiv 2504.19413](https://arxiv.org/abs/2504.19413)
- [측정·자체보고]〔원문 확인〕 LoCoMo LLM-judge(J) 전체: full-context 72.90, Mem0g 68.44, Mem0 66.88, Zep 65.99. 검색 토큰 26,031 / 3,616 / 1,764 / 3,911; p95 지연 17.117s / 2.590s / 1.440s / 2.926s. **Temporal 범주 J**: Mem0g 58.13, Mem0 55.51, A-Mem*(재실행) 49.91, Zep 49.31, LangMem 23.43, OpenAI 메모리 21.71(생성된 메모리에 타임스탬프가 대부분 빠져서라고 저자 설명) — [Mem0 논문](https://arxiv.org/abs/2504.19413). Zep은 이 평가를 공개 반박했다는 보고〔2차 요약〕 — [lhl 분석](https://github.com/lhl/agentic-memory/blob/main/ANALYSIS-arxiv-2504.19413-mem0.md)
- [관행·벤더 문서]〔검색 발췌〕 2026-04 신규 알고리즘: 2-pass(추출 후 ADD/UPDATE/DELETE 조정)를 **단일 LLM 호출 ADD-only**로 교체, "nothing is overwritten or deleted", 플랫폼 기본값 — [Mem0 마이그레이션 문서](https://docs.mem0.ai/migration/platform-v2-to-v3)
- [측정·벤더 보고]〔검색 발췌〕 신규 알고리즘: LoCoMo 71.4→92.5, LongMemEval 67.8→94.4, BEAM 64.1(1M)/48.6(10M). 회사 X 게시물은 91.6 / 93.4로 약간 다름(원인 미확인). 관리형 플랫폼의 비공개 최적화 포함 — [mem0 GitHub README](https://github.com/mem0ai/mem0), [Mem0 X 게시물](https://x.com/mem0ai/status/2044794770426605976)
- [벤더 인정]〔검색 발췌〕 ADD-only에서는 knowledge-update(LongMemEval 93.6)가 가장 어려운 범주이고 옛 사실이 남아 **오래된 사실이 다시 표면화될 수 있으며** 메모리 수가 계속 증가 — [Mem0 memory-evaluation 문서](https://docs.mem0.ai/core-concepts/memory-evaluation)

**A-MEM / MemoryBank / 감쇠(decay)**
- [제안]〔원문 확인〕 A-MEM: 새 메모리 추가 시 Link Generation과 **Memory Evolution** 모듈이 기존 노트의 맥락 표현·속성을 갱신 — 기존 노트를 제자리에서 다시 쓰는 방식(위키의 "기존 페이지 재작성"과 동형) — [A-MEM, arXiv 2502.12110](https://arxiv.org/abs/2502.12110)
- [제안]〔검색 발췌〕 MemoryBank: Ebbinghaus 망각 곡선으로 시간·중요도에 따라 memory strength 조정(A-MEM 논문의 서술) — [A-MEM 논문](https://arxiv.org/abs/2502.12110)
- [측정·자체보고]〔원문 확인〕 FadeMem(2026-01): 차등 감쇠율로 "45% storage reduction" — [arXiv 2601.18642](https://arxiv.org/abs/2601.18642)

**LongMemEval (ICLR 2025)와 2026년 점수**
- [측정]〔원문 확인〕 500문항, 5개 능력(information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention). 상용 어시스턴트·long-context LLM "30% accuracy drop"; long-context LLM은 LongMemEval_S에서 30~60% 하락, 상용 시스템은 더 쉬운 설정에서 30~70% 정확도. 저장 단위는 session보다 **round**가 최적; "further compression into individual user facts harms overall performance due to information loss"(단 multi-session 추론은 개선) — [LongMemEval, arXiv 2410.10813](https://arxiv.org/abs/2410.10813)
- [측정·자체보고]〔원문 확인〕 Chronos(2026-03) Table 1: Chronos Low 전체 92.60 / KU 96.15 / TR 90.23; Honcho 90.40 / 94.87 / 88.72; EmergenceMem Internal 86.00 / 83.33 / 85.71; Mastra 84.80 / 85.90 / 85.71 — [arXiv 2603.16862](https://arxiv.org/abs/2603.16862)
- [측정·자체보고]〔원문 확인〕 Reglos(2026-11) LongMemEval-S 유형별(Qwen3.8-27B): **Knowledge update(78문항) — Reglos 85.9, EverOS 85.9, RAG 88.5, MemOS 79.5, Mem0 75.6**; Temporal(133) — 84.2 / 83.5 / 75.2 / 75.2 / 43.6. 전체: raw retrieval 78.8, full context 68.0, Mem0 65.6, MemOS 73.0, EverOS 80.4, Reglos 84.0 — [arXiv 2611.06049](https://arxiv.org/abs/2611.06049)
- [측정]〔원문 확인〕 LongMemEval KU 하위집합 자체의 한계: 채점 프롬프트가 설계상 **대체된 값과 새 값을 함께 답해도 정답 처리**하고, 78문항에 현재값 질문과 과거 조회(lookback) 질문이 섞여 있다. 같은 채점기로 짝 비교하면 "둘 다 저장하고 새 것을 먼저 랭크" 78.2% vs "무효화=삭제" 80.8%로 집계상 동률(p = 0.83)이지만 이는 상쇄다: **삭제 방식이 현재값 층에서 11:0으로 이기고 lookback 층에서 1:10으로 진다**(둘 다 유의) — [Merge Without Measure, arXiv 2612.15556](https://arxiv.org/abs/2612.15556) (저자는 경쟁 벤더 Mnemoverse.AI 소속)

**MemoryAgentBench (ICLR 2026) — Selective Forgetting / 충돌 해결**
- [측정]〔원문 확인〕 FactConsolidation(262K 토큰, 번호가 큰 사실이 최신) Table 3, FC-SH / FC-MH 정확도(%): long-context GPT-4o 60.0 / 5.0, GPT-4o-mini 45.0 / 5.0, Claude-3.7-Sonnet 43.0 / 2.0, GPT-4.1-mini 36.0 / 5.0; BM25 48.0 / 3.0; HippoRAG-v2 54.0 / 5.0; GraphRAG 14.0 / 2.0; **Mem0 18.0 / 2.0; Cognee 28.0 / 3.0; Zep 7.0 / 3.0; MemGPT 28.0 / 3.0; MIRIX 14.0 / 2.0**. RAG·상용 메모리 에이전트는 GPT-4o-mini 백본. "all methods fail on the multi-hop situation (with achieving at most 7% accuracy)" — [MemoryAgentBench v3](https://arxiv.org/abs/2507.05257)
- [측정]〔원문 확인〕 문맥 길이 효과(Table 5): FC-SH GPT-4o 92.0(6K) → 88.0(32K); o4-mini 100.0 → 61.0. FC-MH GPT-4o 28.0 → 10.0; o4-mini 80.0 → 14.0. 프롬프트로 덮어쓰기 정책을 지시하는 ablation(Table 19): FC-SH 36.0→40.0, FC-MH 5.0→4.0 — "Selective Forgetting cannot be solved by prompt engineering alone, and requires dedicated memory mechanism design" — [MemoryAgentBench v3](https://arxiv.org/abs/2507.05257)
- [측정]〔원문 확인〕 Salesforce 재분석(2026-10-06): 벤치마크 자체 규칙("the newest statement about a fact wins")을 학습 없는 resolver로 실행하면 공식 지표 **80.25%**(held-out 3개 목록 74.5%). 나머지 중 67문항은 공개 정답이 last-write 그래프로는 도달 불가하고 **덮어써진 문장이 있어야** 도달 가능 — 262K 멀티홉 문항의 1/3. 규칙이 푸는 문항에서 long-context 모델 2종·BM25 재구현은 84.7 / 82.6 / 41.6%, 그 67문항에서는 10.4 / 11.9 / 6.0%. 한계: 학습·구조화 저장소를 가진 메모리 시스템은 실행하지 않음 — [arXiv 2610.09193](https://arxiv.org/abs/2610.09193)
- [측정·자체보고]〔원문 확인〕 TEPA(2026-08): 충돌하는 새 증거가 오면 옛 precedent를 "revoked archive"로 옮겨 **일반 검색에서는 빼고 감사용으로 보존**. 전면 반전(full reversal) 성공률 — 통제 환경: append-only 0.210, last-write-wins 0.210, **메모리 없음 0.309**, TEPA 0.950; 실제 파일 실행: 0.203 / 0.203 / 0.298 / 0.950; reactive forgetting 0.771. MemoryAgentBench SH-6k: append-only 0.583, last-write-wins 0.890, TEPA 0.890(revocation 없는 변형 0.630). 저자: 현재 키 교체가 싱글홉 통합의 결정적 연산 — [TEPA, arXiv 2608.07429](https://arxiv.org/abs/2608.07429)
- [측정·자체보고]〔원문 확인〕 "Don't Ask the LLM to Track Freshness"(2026-05-31, 독립 저자 프리프린트): LLM은 후보 추출만 하고 최신값 선택은 Python `max(serial)`로. 동일 설정 비교에서 FC-SH **67.2 → 78.0(+10.8pp, gpt-4o-mini)**, 격차는 6K에서 +8pp, 262K에서 +21pp(단 resolver·프롬프트·출력 형식이 함께 바뀐 전체 파이프라인 비교). gpt-4o로 FC-SH 94.8%, FC-MH 30.2%(mini) / 51.5%(4o). 반면 실제 타임스탬프가 있는 LongMemEval KU 교차 점검에서는 **57.8%(26/45) vs LLM 판단 64.4%(29/45), 신뢰구간 중첩 — 우위 없음**; 저자 결론은 "current-value conflict"에 한정된 원리 — [arXiv 2606.01435](https://arxiv.org/abs/2606.01435)

**갱신 전파(파생 메모리) — Karpathy Wiki가 직접 평가된 벤치마크 포함**
- [측정]〔원문 확인〕 MEME(KAIST·Tübingen·NAVER, 2026-05-12): 6개 시스템 × 100 에피소드, 전부 gpt-4.1-mini. 정확도(ER / Agg / Tracking / Deletion / **Cascade / Absence** / Overall): BM25 1.00 / 0.05 / 0.16 / 0.27 / 0.02 / 0.00 / 0.25; text-embedding-3-small 0.96 / 0.33 / 0.46 / 0.17 / 0.04 / 0.00 / 0.33; Mem0 0.67 / 0.35 / 0.43 / 0.21 / 0.03 / 0.00 / 0.28; Graphiti 0.03 / 0.01 / 0.04 / 0.09 / 0.02 / 0.01 / 0.03; **MD-flat(단일 마크다운 파일을 read/write/append로 관리) 0.94 / 0.45 / 0.77 / 0.25 / 0.06 / 0.05 / 0.42(최고)**; **Karpathy Wiki 0.11 / 0.18 / 0.27 / 0.03 / 0.01 / 0.02 / 0.10**(ingest $1.17/ep, inference $0.22/ep — 가장 비쌈). 6개 평균 Cascade 0.03, Absence 0.01 — [MEME, arXiv 2605.12477](https://arxiv.org/abs/2605.12477)
- [측정]〔원문 확인〕 MEME의 Karpathy Wiki 구성: LLM이 세션마다 지식을 날짜별 daily log로 추출하고 주기적으로 주제별 concept article로 컴파일, 검색은 article을 읽음(참고문헌은 Karpathy gist). 실패 기제: "Karpathy retains the change event in its daily log, but the query agent navigates only to the rule + pre-change source and **never opens the daily log containing the change event**." — [MEME](https://arxiv.org/abs/2605.12477)
- [측정]〔원문 확인〕 MEME에서 격차를 좁힌 유일한 구성: MD-flat + Claude Opus 4.7(20 에피소드 부분집합) Cascade 0.32, Absence 0.59, Overall 0.55. 기제: "At ingest, Opus writes the current value and **an explicit contingency entry naming the parent**. When the change later arrives, it scans for dependent contingency entries and **writes the propagated value in place**." 같은 Opus도 Mem0·Graphiti에는 효과 없음(사실 분해·트리플 추출이 의존 문구를 벗겨냄). 비용은 gpt-4.1-mini 기준선의 약 70배이며 Exact Recall·Tracking은 오히려 하락 — [MEME](https://arxiv.org/abs/2605.12477)
- [측정·자체보고]〔원문 확인〕 DUNE(2026-12-02): 사실 하나의 갱신이 거기서 파생된 결론·답·계획을 무효화("derived memories", DB의 materialized view 유지에 비유). 증거=노드, 의존=엣지로 갱신 전파. DRM-bench(2세션 시나리오 3,200개)에서 source update 84.8%, **derived update 73.6%**(시험 방법 중 최고) — [DUNE, arXiv 2612.03740](https://arxiv.org/abs/2612.03740)
- [의견·논문 주장]〔원문 확인〕 EverMemBench: 시간 추론은 "version semantics beyond retrieval"(어느 진술이 어느 것을 대체하는지)을 요구 — [arXiv 2602.01313](https://arxiv.org/abs/2602.01313)
- [측정·자체보고]〔원문 확인〕 Mem++(2026-10-01, UT Austin·AIDAChip): 문서를 날짜·작성자와 함께 통째로 저장, 쓰기 시점에 생성 모델 호출 없음, 읽기 시점에 질문 시점 이전 문서만 검색. "Unlike systems that overwrite older versions, Mem++ keeps them and leaves the choice to the answering model." OrgMemBench에서 최강 메모리 기준선 대비 +8.0~13.1점, gpt-4.1-mini에서 RAG 대비 +2.6점. 중복을 묶고 옛 충돌 버전을 **삭제 없이 superseded 표시**하는 consolidation 연산자는 "disabled in all headline runs" — [Mem++, arXiv 2610.02002](https://arxiv.org/abs/2610.02002)

### Inferences
- **지지되는 설계 = 이력 보존 + 현재값 명시 + 옛 값은 기본 경로에서 제외.** 세 갈래 측정이 같은 곳을 가리킨다: ① 무효 표시 없는 append-only는 0.583(싱글홉), 전면 반전에서는 메모리 없음보다 나쁜 0.210(TEPA); ② 삭제는 현재값 질문에서 11:0으로 이기지만 lookback에서 1:10으로 지고(2612.15556), 덮어써진 문장이 필요한 문항이 MAB 262K 멀티홉의 1/3(2610.09193); ③ "최신이 이긴다"는 결정적 규칙이 LLM 매개 처리보다 낫거나 같다(80.25%, +10.8pp; 단 LongMemEval KU에서는 동률).
- **LongMemEval KU 점수로 시스템을 고르면 안 된다.** 상위권 94~96%로 포화, raw RAG(88.5)가 메모리 시스템(85.9)을 이기는 표가 있고, 채점기가 옛 값 병기를 허용하며, Zep 그래프는 gpt-4o-mini에서 full-context보다 낮았다.
- **Karpathy 패턴에 대한 직접 측정은 불리하다**(MEME 0.10). 다만 이는 gpt-4.1-mini로 돌린 한 가지 구현(daily log → concept article 컴파일)의 결과이고, 같은 파일 기반인 MD-flat은 최고점(0.42)이었다. 읽히는 실패 원인은 두 가지: (a) 컴파일 단계의 손실(Exact Recall조차 0.11), (b) **변경 이벤트가 log에만 남고 concept 페이지로 전파되지 않아 질의 에이전트가 열지 않음**. 즉 "append-only log.md에 기록했다"는 것만으로는 갱신이 반영된 것이 아니다.
- 전파 문제의 현재 최선은 **ingest 시점에 의존 관계를 명시적으로 적어 두고(“X는 Y에 의존”), Y가 바뀌면 의존 항목을 찾아 전파된 값을 제자리에 써 넣는 것**(MEME의 Opus 기제, DUNE의 의존 그래프). 이는 강한 모델 + 문장을 보존하는 저장 형식에서만 작동했고 비용이 크다(~70배) → 위키에서는 "페이지 ↔ 근거 raw" 및 "페이지 ↔ 의존 페이지" 링크를 frontmatter에 구조화해 전파 대상을 결정적으로 찾는 쪽이 합리적이다(추론).
- 문맥이 길수록 충돌 해결이 급락한다(FC-SH GPT-4o 92 → 88 → 60 @ 6K/32K/262K). 충돌을 읽기 시점에 LLM이 풀게 두지 말고 **쓰기 시점에 해소해 페이지를 작고 일관되게 유지**하는 것이 유리하다. 프롬프트 지시만으로는 해결되지 않는다(Table 19).
- Mem0의 UPDATE/DELETE → ADD-only 전환은 "쓰기 시점의 LLM 파괴적 판단"을 벤더가 포기했음을 시사하지만, 그 대가(옛 사실 재표면화)도 벤더가 인정한다. 순수 append도 순수 덮어쓰기도 답이 아니다.

### Gaps
- Mem0 신규 알고리즘·Letta·MIRIX의 지식 갱신 수치는 벤더 문서의 검색 발췌뿐이며 독립 재현을 찾지 못했다.
- 시간 기반 감쇠(MemoryBank, FadeMem)가 **지식 갱신 정확도**를 높인다는 측정은 찾지 못했다(저장량 감소만 보고).
- MEME의 Karpathy Wiki 구현이 gist의 lint·index.md 운용을 얼마나 충실히 재현했는지(부록 C 설정)는 확인하지 못했다. 더 강한 모델로 Karpathy Wiki를 돌린 결과도 없다(모델 교체 실험은 Mem0·Graphiti·MD-flat만).
- TEPA·DUNE·Mem++·Reglos·Chronos 수치는 모두 저자 자체보고이고 독립 재현이 없다. DUNE PDF는 "Published as a conference paper at ICLR 2027" 머리말을 달고 있으나 채택 여부는 확인하지 못했다.

## 2. 지식 충돌 문헌: 충돌하는 출처를 받은 LLM은 어떻게 행동하며, 어떤 해결 정책이 권장되는가?

### Takeaway
LLM은 충돌하는 컨텍스트를 날짜·권위가 아니라 **질의 관련성, 반복 횟수, 제시 순서, 자기 내부 지식과의 일치**로 해결하고, 지시가 없으면 충돌 자체를 답에 반영하지 못한다. 권장 정책은 충돌 유형별로 다르며(**시점 차이 → 최신 우선 + 옛 출처 언급 가능, 견해·연구 결과 차이 → 중립적 병기, 오정보 → 배제**), 충돌 유형을 명시해 주면 크게 개선되지만 LLM의 유형 분류 정확도는 59~65%에 그친다.

### Cited Findings
- [서베이]〔원문 확인〕 Xu et al.(EMNLP 2024): 3유형 분류(context-memory / inter-context / intra-memory). inter-context 충돌의 원인으로 오정보와 함께 **outdated information**을 명시("The retrieved documents may contain updated and outdated information ... simultaneously"). 인용된 행동 소견: 모델은 "favor context directly pertinent to the query and context that aligns with the model's inherent parametric knowledge", 더 많은 문서가 뒷받침하는 답을 선호, "significant sensitivity to the order in which data is introduced", "favor evidence that appears most frequently within the context", 내부 기억과 일치하는 외부 정보에 confirmation bias — [arXiv 2403.08319](https://arxiv.org/abs/2403.08319)
- [서베이의 권고 정리]〔원문 확인〕 바람직한 동작은 "pinpoint the conflicts and provide distinct answers"(Wang et al. 2023 인용); LLM은 충돌의 **존재** 탐지는 잘하지만 충돌 구간을 특정하고 구분된 답을 내는 데는 약함. "Blindly being 'faithful' to context or knowledge is undesirable"; 일부 연구자는 사용자가 구분된 답을 보고 스스로 판단하게 해야 한다고 봄 — [arXiv 2403.08319](https://arxiv.org/abs/2403.08319)
- [측정]〔원문 확인〕 ConflictBank(2024-08; claim-evidence 7,453,853쌍, QA 553,117쌍; misinformation / temporal / semantic 충돌): "strong confirmation bias"; 모델이 증거 순서에 민감하고 "larger models tending to favor later pieces"; temporal·semantic 충돌에서 misinformation 충돌보다 memorization ratio가 낮음(= 외부 증거를 더 따름) — [ConflictBank, arXiv 2408.12076](https://arxiv.org/abs/2408.12076)
- [측정]〔원문 확인〕 "Rational Synthesizers or Heuristic Followers?"(2026-01): "persistent Primacy Effect"(첫 증거가 앵커), 패러프레이즈 반복이 믿음 수정을 키움 — "LLMs conflate repetition with consensus" — [arXiv 2601.06189](https://arxiv.org/abs/2601.06189). ※ ConflictBank의 "후행 선호"와 방향이 다름 → 순서 효과는 있으나 방향은 설정 의존
- [측정]〔원문 확인〕 Wan, Wallace, Klein(ACL 2024): "Models over-rely on document relevance" — 관련성을 높이는 교란은 설득력을 크게 바꾸지만 문체적 신뢰 신호는 영향이 작음 — [arXiv 2402.11782](https://arxiv.org/abs/2402.11782)
- [측정]〔원문 확인〕 WikiContradict(NeurIPS 2024 D&B; 사람이 주석한 253개 사례): 모순되는 두 지문을 주면 GPT-4 포함 모든 모델이 충돌을 반영한 답을 내는 데 실패(특히 암묵적 충돌). 모순에 주의하라고 프롬프트하면 개선 — 최고 모델 Llama-3-70b-instruct **10.4% → 43.8%**, 단 개선은 주로 명시적 충돌 사례에서 발생 — [WikiContradict, arXiv 2406.13805](https://arxiv.org/abs/2406.13805)
- [제안+측정]〔원문 확인〕 Cattan et al.(Google Research 등, 2025-06) CONFLICTS: 5유형과 기대 동작 — ① No conflict: 대안·불확실성 없이 직접 답, ② Complementary information: 부분 답들을 종합, ③ **Conflicting opinions or research outcomes: "explicitly reflect the debate ... and neutrally summarize the different viewpoints"**, ④ **Conflict due to outdated information(Freshness): "prioritize the up-to-date information, while optionally acknowledging the presence of outdated sources"**, ⑤ Misinformation: 부정확한 출처를 무시하고 검증된 정보에 근거. 458개 질의(161 / 115 / 115 / 62 / 5), 65%가 충돌로 표시. **충돌 유형 예측 정확도: GPT-4o 59.2%, Gemini 2.5 Flash 65.3%(최고)**. 유형을 프롬프트에 주면(Pipeline / Taxonomy-aware / Oracle) 기대 동작 준수가 개선되고 Oracle이 상한 — [arXiv 2506.08500](https://arxiv.org/abs/2506.08500)
- [측정]〔원문 확인〕 판정이 맞아도 **조립 형식**이 결과를 바꾼다: 같은 정답 판정 사실을 평문으로 이어 붙이면("The user lives in Boston. The user moved to Austin.") 생성기가 "Boston"이라 답하고, 유효성을 표시하고 비현재값을 빼면("CURRENT: The user moved to Austin.") 맞힌다 — [arXiv 2611.17338](https://arxiv.org/abs/2611.17338)
- [측정]〔2차 요약〕 Fang et al.(2025): 지문에 인위적 날짜를 넣으면 7개 모델의 LLM reranker가 내용 변화 없이도 더 새 날짜 문서를 상위로 올림 — [Semantic Scholar 항목](https://www.semanticscholar.org/paper/Do-Large-Language-Models-Favor-Recent-Content-A-on-Fang-Tao/b642713476bd67a51f330efb0e8cf4e26e6961b7)
- [제안]〔검색 발췌〕 Re³(ACL 2026): 충돌 클러스터마다 가장 최근 발행 타임스탬프의 버전을 승자로 지정하는 recency filter — [ACL 2026](https://aclanthology.org/2026.acl-long.1180.pdf)
- [의견]〔검색 발췌〕 LLM Wiki v2(커뮤니티 gist): "never silently overwrite" — 충돌 주장은 두 출처와 함께 "Disagreements & open questions" 절에. 사실(fact)에는 supersession이 맞지만 주장(claim)과 구분해야 한다는 댓글 — [LLM Wiki v2 gist](https://gist.github.com/rohitg00/2067ab416f7bbe447c1977edaaa681e2)

### Inferences
- 날짜·상태 표시 없이 상충 문장이 한 페이지에 나란히 있으면, 그 페이지를 읽는 LLM은 관련성·반복·순서로 한쪽을 골라 쓰고 충돌을 드러내지 않을 가능성이 높다(WikiContradict 10.4%, 2611.17338의 Boston/Austin 예). **충돌은 발견 즉시 구조적으로 표시**해야 하고(현재값 표식, 대체된 값 분리), 각 주장에는 출처와 출처 날짜가 붙어야 한다.
- 정책은 유형 분기형이 근거에 맞는다(CONFLICTS 분류를 위키에 옮김): ① 같은 속성의 시점 차이 → 출처 날짜가 최신인 값을 현재값으로, 옛 값은 superseded(언제·무엇에 의해)로 남김, ② 견해·연구 결과 차이 → 양쪽을 출처와 함께 중립 병기하고 자동 판정 금지, ③ 오정보로 판단되는 경우 → 본문에서 배제하되 판정 근거 기록, ④ 판별 불가 → 사람 검토 큐.
- LLM의 유형 분류가 59~65%이므로 **lint가 "구버전이니 지운다"를 자동 실행하는 것은 위험**하다. 탐지·분류 제안까지는 LLM, 적용은 결정적 규칙(출처 날짜 비교) 또는 사람 승인으로 분리하는 편이 근거에 부합한다.
- 반복 편향("repetition = consensus")은 위키에 특유의 위험을 만든다: 같은 옛 사실이 여러 페이지에 복제돼 있으면 한 페이지만 고쳐도 LLM은 다수인 옛 값을 따른다 → 사실은 한 곳(canonical 페이지)에만 두고 나머지는 링크로 참조(추론).
- reranker의 날짜 편향은 양날이다: 날짜 메타데이터가 정확하면 최신 페이지가 자연히 우선되지만, 페이지 수정일을 사실의 유효일처럼 쓰면 LLM이 방금 서식만 고친 낡은 페이지를 "최신"으로 취급한다 → "사실이 유효해진 날짜"와 "페이지가 편집된 날짜"를 분리해야 한다(Zep의 T / T′).

### Gaps
- "출처 날짜 우선"과 "출처 권위 우선" 정책을 직접 비교한 통제 실험은 찾지 못했다(Re³는 제안이며 효과 수치는 미확인, 전문 미열람).
- Fang et al.(recency bias in reranking)은 원문을 열지 못해 수치 없이 정성 서술만 인용.
- 순서 효과의 방향(후행 선호 vs 초두 효과)은 논문 간 상충하고 실험 조건을 대조하지 못했다.
- 이 문헌들은 모두 QA 응답 시점의 행동을 잰 것이다. **LLM이 위키 페이지를 쓰는 시점**(ingest 중 기존 페이지와 새 출처가 충돌할 때 무엇을 남기는가)을 직접 잰 연구는 찾지 못했다.

## 3. LLM이 구축한 지식베이스의 중복 제거·엔티티 해석: 방법과 측정 정확도

### Takeaway
표준 파이프라인은 **blocking → 임베딩 후보 → LLM 확인 → 병합**이고, LLM 매칭 자체는 데이터셋에 따라 F1 76~98로 오류가 남는다. 2026년 말의 초점은 정확도보다 **병합의 가역성**이다: 점검된 6개 출시 시스템 중 병합 오류율을 밝히거나 자체 저장소에서 병합을 되돌릴 수 있는 것은 사실상 없다.

### Cited Findings
- [측정]〔원문 확인〕 Deg-RAG "Less is More"(2025-10): GraphRAG·HippoRAG 등은 "typically rely on string-matching heuristics to merge similar entities, leaving many duplicates unresolved". LLM 생성 KG에서 **엔티티·관계 약 40%를 제거**하면서 4개 그래프 RAG 방법 × 4개 QA 벤치마크에서 성능 향상. blocking·임베딩·유사도·병합 방식을 비교한 결과 **entity type 기반 blocking**이 semantic·structure 기반보다 효과적 — [Deg-RAG, arXiv 2510.14271](https://arxiv.org/abs/2510.14271)
- [코드 리뷰]〔원문 확인〕 Microsoft GraphRAG의 엔티티 매칭은 "Exact uppercased string match ... There is no fuzzy stage and no threshold"(대문자화한 이름이 같으면 인덱싱 시 묶음) — [Merge Without Measure, arXiv 2612.15556](https://arxiv.org/abs/2612.15556) (Microsoft 공식 문서로는 직접 확인 못 함)
- [측정]〔원문 확인〕 Peeters, Steiner, Bizer(EDBT 2025) "Entity Matching using Large Language Models": GPT-4 최고 zero-shot F1 — WDC Products 89.61, Abt-Buy 95.78, Walmart-Amazon 89.67, **Amazon-Google 76.38**, DBLP-Scholar 89.82, DBLP-ACM 98.41. 미지 엔티티 전이에서 "GPT4 outperforms the best PLM by 40% to 68%" — [arXiv 2310.11244v4](https://arxiv.org/abs/2310.11244)
- [측정]〔검색 발췌〕 Yamamoto & Takeda(ISWC 2025 companion): LLM으로 매핑을 검증하는 filtering은 유효하나 expansion 단계는 **후보 목록에 정답이 없어도 LLM이 하나를 고르려 해** 정밀도가 낮음 — [CEUR-WS Vol-4085](https://ceur-ws.org/Vol-4085/paper32.pdf)
- [제안]〔검색 발췌〕 ProLEA(EMNLP 2025 Findings): 유사도로 후보를 좁히고 LLM이 엔티티 프로필로 재평가, LLM 예측과 임베딩 정렬의 충돌은 임계값 메커니즘으로 조정 — [ProLEA](https://preview.aclanthology.org/author-page-yu-wang-polytechnic/2025.findings-emnlp.1093.pdf)
- [관행]〔검색 발췌〕 Elastic: 하이브리드 검색으로 후보를 좁힌 뒤 LLM이 최종 판정하고 **판정 이유를 설명해 감사 가능**하게 함 — [Elastic Search Labs](https://www.elastic.co/search-labs/en/blog/elasticsearch-entity-resolution-llm-semantic-search)
- [관행·벤더]〔검색 발췌〕 Graphiti는 엔티티·엣지마다 모델 호출이 필요했던 중복 제거를 비용 때문에 결정적 사다리(exact match → 이름 엔트로피 점검 → MinHash/LSH, Jaccard 0.9 게이트 → LLM)로 재구축 — [Zep 블로그](https://blog.getzep.com/graphiti-hits-20k-stars-mcp-server-1-0/)
- [코드 리뷰, 이해상충 있음]〔원문 확인〕 "Merge Without Measure"(PDF 스탬프 2026-09-02, Mnemoverse.AI): Mem0, Graphiti, Letta, Microsoft GraphRAG, Cognee, LangMem 6개를 고정 버전의 코드·문서·메인테이너 스레드로 검토. 확인된 임계값은 전부 하드코딩 상수이고 LLM으로 판정하는 시스템도 오류율을 공개하지 않음. Merge Accountability Criteria(오류율 명시 / 자체 저장소에서 병합 가역 / 임계값이 오류 예산에서 유도) 16개 셀 중 **15개 부정, 1개 부분 충족 — "letta-code keeps every prior state in git but records no merge decision, a history with nothing to point at."** Graphiti는 병합 기록(`resolve_extracted_nodes`의 세 번째 반환값)을 버림; LangMem의 put은 "blind overwrite with no entity model". "No memory system was run" — [arXiv 2612.15556](https://arxiv.org/abs/2612.15556)
- [측정, 미러 404로 미열람]〔검색 발췌〕 후속 "My Mom Is Not Your Mom": Graphiti·Cognee는 엔티티 해석에서 두 화자의 지시 대상을 한 노드로 묶는 false merge, Mem0는 consolidation 단계에서 실패; 효과는 Graphiti가 가장 크고 Mem0가 가장 작음 — [arXiv 2612.25673](https://arxiv.org/html/2612.25673)
- [의견·실무 보고]〔검색 발췌〕 GraphRAG 실사용: 여러 타입을 가진 엔티티 상위 20개가 평균 4~7개 타입, 10~200개 설명과 연결 — [DEV Community](https://dev.to/eyanpen/the-biggest-pitfall-in-graphrag-one-entity-seven-identities-5d8d)

### Inferences
- 위키의 "같은 개념, 전혀 다른 제목의 두 페이지"는 GraphRAG의 문자열 일치 한계와 같은 문제다. 제목이 아니라 **페이지의 한 줄 정의/요약 임베딩으로 후보를 뽑고 LLM이 확인**해야 잡힌다 → 각 페이지 frontmatter에 정의 한 줄과 `aliases`를 두는 것이 탐지의 전제이고, 새 페이지를 만들기 전 "기존 페이지·alias 검색"을 ingest 절차에 넣는 것이 사후 lint보다 싸다(추론).
- LLM 확인 단계에는 "일치 없음"을 명시적 선택지로 주어야 과병합을 줄인다(Yamamoto & Takeda). F1 76~98은 수백 페이지 규모에서 오병합이 실제로 생긴다는 뜻이므로 **병합은 제안으로만 생성하고, 적용은 사람 승인 + git 커밋 1건**이 근거에 맞다(gist 댓글의 "human click to apply merges"와 일치).
- git 추적 위키는 "이전 상태 보존"은 공짜로 얻지만 letta-code가 지적받은 것처럼 **병합 결정 자체**(무엇을 무엇과 왜 합쳤는지, 후보 점수)는 따로 기록해야 한다 → log.md에 병합 레코드, 커밋 메시지에 대상 페이지 명시.
- 병합 시 구 페이지를 지우지 말고 canonical 페이지를 가리키는 redirect stub + alias로 남기면 기존 링크가 유지되고 병합이 가역적이다(5번 Wikipedia 관행과 연결).
- blocking을 타입별(인물 / 개념 / 프로젝트 / 출처 요약 등)로 하면 후보 수와 오병합이 준다(Deg-RAG) — index.md를 타입별로 구획하는 Karpathy 구조와 잘 맞는다.

### Gaps
- **마크다운 위키 페이지 단위**의 중복 탐지 정밀도·재현율을 잰 연구는 찾지 못했다. Deg-RAG의 40%는 그래프 엔티티 기준, Peeters의 F1은 상품·서지 레코드 기준이라 위키에 그대로 옮길 수 없다.
- "Merge Without Measure"는 시스템을 실행하지 않은 코드 리뷰이고 저자가 경쟁 벤더 소속이다. 후속 실측 논문(2612.25673)은 원문을 열지 못했다.
- Microsoft GraphRAG 공식 문서, KGGen/MINE 수치는 확인하지 못했다.

## 4. 버전 관리와 감사 가능성: git 이력, 낙관적 동시성, append-only supersession, 원자료 해시, valid-from/last-verified 메타데이터

### Takeaway
git 기반 메모리와 원자료 해시 기반 stale 탐지는 **여러 구현에 쓰이는 관행**이지만 효과를 잰 수치는 거의 없다. 측정 근거가 있는 것은 두 가지다: 증거가 바뀌었을 때 파생 메모리를 고치기보다 **해당 원자료만 골라 다시 읽는 편이 가장 싸다**는 것, 그리고 git 이력만으로는 "왜 바뀌었는지"가 남지 않는다는 것.

### Cited Findings
- [측정]〔원문 확인〕 "When Evidence Changes"(2026-10-02; 공개 ICU 기록의 투약·문제 목록 과제, 7B 모델 2종, 메모리는 검색 없이 전량 제공, 비용에 ingest·수정·매 사용 포함): 근거 문서가 철회·교체될 때 full / source-filtered 재읽기 vs 캐싱·재구축·graph-local repair 비교. 짧은 레코드에서 local repair는 재구축보다 수정 토큰 5~10배 절감이나 "**every memory pipeline costs at least twice full re-reading**". 레코드를 약 10,000토큰으로 늘리면 2~14회 사용 후 메모리 누적 비용이 full 재읽기보다 낮아지지만 "**source-filtered re-reading remained cheapest**". 교체 연구의 주요 확증 검정 4개는 모두 유의하지 않음 — [arXiv 2610.03902](https://arxiv.org/abs/2610.03902)
- [관행·벤더 문서]〔검색 발췌〕 Letta Context Repositories / MemFS: 메모리를 마크다운 파일로 투영하고 git으로 관리. "every change to memory is automatically versioned with informative commit messages"; 버전 이력·충돌 해결·"저장된 메모리와 미커밋 변경 사이의 명확한 경계". 백그라운드 메모리 서브에이전트(dreaming, memory doctor)는 **git worktree**에서 병행 갱신하고 git 충돌 해결로 병합 — [Letta 블로그](https://www.letta.com/blog/context-repositories), [Letta MemFS 문서](https://docs.letta.com/letta-code/memfs)
- [코드 리뷰]〔원문 확인〕 git에 모든 이전 상태를 두는 letta-code조차 병합 **결정**은 기록하지 않는다("a history with nothing to point at") — [arXiv 2612.15556](https://arxiv.org/abs/2612.15556)
- [제안]〔원문 확인〕 MemTX(2026-07): 현행 메모리 시스템은 수락된 쓰기를 "immediately actionable truth"로 취급해 오염된 도구 결과나 stale 쓰기가 바로 믿음이 됨 → transactional belief commit 제안 — [MemTX, arXiv 2607.23929](https://arxiv.org/abs/2607.23929). MemTxn(2026-07): 갱신이 **출처로 뒷받침되는지** 쓰기 경로에서 검증하고 뒷받침되는 값만 커밋; "storage atomicity can make a physical write all-or-nothing, but it cannot enforce these semantic contracts" — [MemTxn, arXiv 2607.27834](https://arxiv.org/abs/2607.27834)
- [제안]〔원문 확인〕 CoAgent(2026-06): 멀티 에이전트용 낙관적 동시성 제어 — 전체 재시작 대신 **이제 stale이 된 값을 전제로 한 소수의 동작만 식별해 수리**; 고전적 2PL·OCC는 에이전트 환경에서 동시성을 거의 다 포기하게 된다고 주장 — [CoAgent, arXiv 2606.15376](https://arxiv.org/abs/2606.15376)
- [제안]〔검색 발췌〕 ChronoMem(2026-07): 버전 관리되는 MemoryService 래퍼, `rollback_to_version(version_id)`로 스냅샷 복원 — [ChronoMem, arXiv 2607.27773](https://arxiv.org/pdf/2607.27773)
- [관행, LLM Wiki 구현들]〔검색 발췌〕 원자료 해시로 stale 탐지: (a) frontmatter에 `source`, `source_hash`, `created`, `tags` + 컴파일 후 원본이 바뀐 페이지를 표시하는 `provenance_check.py` — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f?permalink_comment_id=6085274); (b) SHA-256을 SQLite provenance 계층에 저장, `check_staleness()`가 재해시 — 저자 왈 "most llm-wiki implementations skip it entirely" — [sakshi-2606/llm-wiki](https://github.com/sakshi-2606/llm-wiki); (c) frontmatter에 SHA-256 기록, stale·orphan은 **표시만 하고 삭제·자동 해결하지 않음** — [ktrysmt/llmwiki](https://github.com/ktrysmt/llmwiki); (d) `state.json`에 해시 추적, `refresh --stale`, 페이지 상태 fresh / stale / orphaned / unverified — [atomicstrata/llm-wiki-compiler](https://github.com/atomicstrata/llm-wiki-compiler); (e) 위키 페이지를 건드리지 않는 별도 `.freshness.json` 매니페스트, 두 페이지가 인용한 원자료가 바뀌면 둘 다 stale — [DEV Community 글](https://dev.to/affineofficial/your-llm-wiki-still-cites-the-old-rate-card-i-wrote-a-freshness-check-for-that-4148); (f) 컴파일 시 원자료 SHA-256을 기록하고 lint가 불일치를 검사하라는 설계 권고 — [dbrowneup/Linus 종합 문서](https://github.com/dbrowneup/Linus/blob/main/docs/syntheses/llm-wiki-synthesis.md)
- [제안·의견]〔검색 발췌〕 LLM Wiki v2(커뮤니티 gist, Karpathy 공식 아님): 새 주장이 옛 주장을 명시적으로 supersede — "Linked, timestamped, old version preserved but marked stale" — [LLM Wiki v2 gist](https://gist.github.com/rohitg00/2067ab416f7bbe447c1977edaaa681e2)
- [의견]〔검색 발췌〕 gist 댓글 1,061개 정독 글: 실패 유형 "notes rot against reality" — **silent supersession, index drift, orphan pages**; 대부분의 감사가 놓치는 것은 지식베이스 **밖에서** 일어난 supersession; 처방은 "supersession callouts instead of silent edits" — [omiid.me](https://omiid.me/notebook/66/i-read-all-1-061-comments-on-karpathy-s-llm-wiki-gist)

### Inferences
- git 추적 위키에 바로 옮길 수 있는 최소 장치: ① **ingest/lint 1회 = 원자 커밋 1건**(Letta의 "커밋된 메모리 vs 미커밋 변경" 경계), ② 페이지 frontmatter에 `sources: [{path, sha256}]`를 두고 lint가 재해시해 stale 표시(다수 구현의 공통 관행; "raw 수정 전에 쓰인 낡은 페이지" 부작용의 직접 처방), ③ 쓰기 직전에 "읽을 때의 blob 해시 == 현재 blob 해시"를 검사해 다르면 쓰기 거부·재시도(낙관적 동시성; "조용한 덮어쓰기"의 직접 처방), ④ 배치 lint는 별도 worktree/브랜치에서 실행 후 병합(Letta 방식).
- "When Evidence Changes"는 Karpathy 패턴의 **불변 raw 계층이 핵심 안전장치**임을 지지한다: raw가 바뀌면 영향 페이지를 LLM으로 "패치"하기보다 **해당 raw만 다시 읽어 그 페이지를 재컴파일**하는 쪽이 싸다. 이를 하려면 페이지 → raw 역참조가 필요하고, 그것이 ②의 `sources` 필드다. 단 7B 모델·임상 기록·단일 저자 프리프린트이고 주요 확증 검정이 유의하지 않았다는 한계가 있다.
- git은 "무엇이 바뀌었나"는 주지만 "왜 바꿨나"는 주지 않는다. append-only log.md에 **결정 레코드**(대상 페이지, 근거 원자료와 해시, 옛 값 → 새 값, 적용한 규칙, 병합이면 후보와 이유)를 남겨야 감사가 완성된다. MemTxn의 "출처로 뒷받침되는 갱신만 커밋"을 위키에 옮기면 "근거 raw를 인용하지 못하는 재작성은 커밋하지 않는다"는 규칙이 된다(추론).
- 편집일(`updated`), 검증일(`last_verified`), 사실의 유효 시작일(`valid_from`)은 서로 다른 필드여야 한다 — Zep의 T/T′ 분리와 5번의 "서식 수정이 검증 시계를 리셋하면 안 된다"가 같은 결론을 가리킨다.

### Gaps
- 낙관적 동시성(버전 불일치 시 쓰기 거부), section 해시, append-only supersession이 **오류를 얼마나 줄이는지 잰 실험은 찾지 못했다.** 모두 제안·관행 수준이다.
- Karpathy gist 댓글 중 "versioned writes that are refused if the page changed since it was read", "section hashes" 원문은 검색으로 찾지 못했다(과제 설명에만 근거). gist 본문도 직접 열지 못했다.
- Anthropic 메모리 도구 문서는 파일 디렉터리 기반 저장과 삭제 명령이 있다는 점만 확인했고, 오래된 메모리의 갱신·정리에 대한 공식 지침은 찾지 못했다 — [Claude Platform Docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool)
- MemTX / MemTxn / ChronoMem의 평가 수치는 확인하지 않았다(설계 주장만 인용).

## 5. 문서 엔지니어링·지식 관리의 신선도 관행 중 LLM 위키로 옮길 수 있는 것

### Takeaway
확립된 관행은 "**소유자 + 마지막 검토일 + 기한 경과 시 자동 알림 또는 CI 실패**"이고, 핵심 교훈은 **편집과 검증의 구분**이다(자동 편집·서식 수정은 검증이 아니다). Wikipedia는 오래됨·중복을 삭제가 아니라 **태그·추적 카테고리·병합**으로 다룬다. 이 절의 출처는 전부 검색 발췌 수준이다.

### Cited Findings
- [관행]〔검색 발췌〕 Google("Software Engineering at Google" 10장): 문서에 **freshness date**를 달아 마지막 검토 시점을 기록하고, 예컨대 **3개월간 손대지 않으면 이메일 리마인더**. 날짜 옆에 소유자 이름을 "Last reviewed by" 바이라인으로 두자 채택이 늘었음. "Like code, documents should also have owners." 공유 위키 시절의 문제: 중요한 문서의 소유 부재, **경쟁 문서, 낡은 정보** — [SWE Book ch.10](https://abseil.io/resources/swe-book/html/ch10.html)
- [관행]〔검색 발췌〕 같은 장 "Deprecating Documents": 목적을 다한 문서는 제거하거나 **obsolete로 표시하고 가능하면 새 정보의 위치를 가리킬 것** — [SWE Book ch.10](https://abseil.io/resources/swe-book/html/ch10.html)
- [관행]〔검색 발췌〕 Google 문서 스타일 가이드: "a small set of fresh and accurate docs is better than a large assembly of 'documentation' in various states of disrepair"; 죽은 문서는 삭제 — [Google docguide best practices](https://google.github.io/styleguide/docguide/best_practices.html)
- [관행]〔검색 발췌〕 Microsoft HVE-core: frontmatter `ms.date`(마지막 **검토**일 — 내용 변경일과 다를 수 있음)를 추적, **90일** 초과 파일을 CI 주석과 GitHub 이슈로 표시 — [HVE-core 문서 유지보수](https://microsoft.github.io/hve-core/docs/contributing/documentation-maintenance). 다른 Microsoft 프로젝트: 주간 스캔이 stale 파일당 이슈 1건 생성, 날짜를 갱신할 때까지 PR 검증 실패 — [physical-ai-toolchain 정책](https://microsoft.github.io/physical-ai-toolchain/contributing/documentation-maintenance)
- [관행·벤더]〔검색 발췌〕 Metabase: freshness = 정책 기간 내 검토된 활성 콘텐츠의 비율; 문서 유형별로 다른 기간; **자동 편집은 검토의 증거가 아님** — [Metabase](https://www.metabase.com/metrics/documentation-freshness)
- [의견·벤더]〔검색 발췌〕 Docsie: 사소한 서식 수정이 검증 시계를 리셋하면 안 되며 의도적인 검토 승인이 필요 — [Docsie](https://www.docsie.io/blog/glossary/doc-verification-content-freshness/). 영향·사용량이 비슷하면 last-reviewed가 가장 오래된 페이지부터 — [Mintlify](https://www.mintlify.com/library/how-to-keep-documentation-up-to-date-with-regular-reviews). 소유자 없는 문서는 검토되지 않는다 — [Document360](https://docs.document360.com/docs/documentation-lifecycle-create-maintain-retire)
- [관행]〔검색 발췌, 일부 미러 경유〕 Wikipedia: `{{Update}}`는 낡은 정보가 있는 문서·절을 표시(사유·대상 지정 가능), `inaccurate=yes`는 낡은 정보로 정확성이 훼손됐을 수 있음을 표시하고 Category:Articles with obsolete information으로 분류. `{{Update after}}`는 지정 날짜까지 숨어 있다가 [needs update]를 띄우나 "only in exceptional cases". 태그된 문서는 Category:Wikipedia articles in need of updating에 수집 — [Template:Update](https://www.Wikipedia.com/wiki/Template:Update), [Wikipedia:Updating information](https://www.Wikipedia.com/wiki/Wikipedia:Updating_information)
- [관행]〔검색 발췌〕 Wikipedia 중복: 같은 주제·같은 유형의 두 페이지(redundant content fork)는 용인되지 않으며 "The more recent article should be merged back into the main article". 병합 시 편집 요약에 원 위치를 링크해 **출처 표기 유지** — [Wikipedia:Content forks](https://wikipedia.com/wiki/POV_fork), [Wikipedia:Copying within Wikipedia](https://www.wikipedia.org/wiki/Wikipedia:CWW), [Help:Merging](https://Www.Wikipedia.org/wiki/H:M)
- [의견]〔검색 발췌〕 "Staleness is a symptom, not the cause. Knowledge doesn't expire on a timer" — 6개월 전 대화가 오늘은 무관해도 내일은 핵심 맥락일 수 있음 — [Penfield Labs 글의 댓글](https://dev.to/penfieldlabs/what-karpathys-llm-wiki-is-missing-and-how-to-fix-it-1988)

### Inferences
- LLM 위키에 옮길 frontmatter 최소 세트: `last_verified`(원자료 대조 또는 사람 승인으로만 갱신), `updated`(편집 시 자동), `sources`(경로+해시), `status`(current / stale / superseded / disputed), `superseded_by`, `aliases`. lint는 "정책 기간 내 검증된 페이지 비율"(Metabase 정의)을 지표로 보고.
- **LLM이 페이지를 다시 썼다는 사실만으로 `last_verified`를 갱신하면 안 된다.** "자동 편집은 검토가 아니다"를 위키에 옮기면 검증일은 (a) 원자료 해시 일치 확인 또는 (b) 사람 승인 때만 갱신된다. 그렇지 않으면 LLM의 잦은 재작성이 모든 페이지를 영구히 "신선"해 보이게 만들고, 2번의 날짜 편향 때문에 읽는 LLM도 그것을 믿는다.
- 시간 경과는 삭제가 아니라 **재검증 트리거**로만, 그것도 문서 유형별로 다르게 써야 한다 — "지식은 타이머로 만료되지 않는다"는 실무 견해와 Wikipedia의 `{{Update after}}` "예외적 경우에만" 지침이 같은 방향이다. 날짜 경과보다 **원자료 해시 변경**이 더 정확한 stale 신호다.
- Wikipedia식 인라인 표식은 마크다운 callout으로 대응된다(예: `> [!stale]`, `> [!disputed]`, `> [!superseded] → [[새 페이지]]`). lint 결과를 본문에 조용히 반영하지 않고 태그로 드러내는 것이 "nobody can tell" 부작용의 직접 처방이며, 2611.17338의 "유효성을 표시한 컨텍스트가 정답을 만든다"는 측정과도 맞는다.
- 개인/소규모 위키에는 "소유자"가 없으므로, 페이지의 책임 주체를 "근거 원자료"로 대체하는 것이 현실적이다(추론).

### Gaps
- 신선도 날짜·CI 게이트가 **문서 정확도를 실제로 얼마나 높이는지**에 대한 통제된 측정은 찾지 못했다(Google의 "채택 증가"는 정성 서술).
- 이 절의 모든 출처는 전문을 열지 못했다. Wikipedia 템플릿 관련 일부 결과는 미러/포크여서 현재 영문판 문구와 다를 수 있고, `{{Contradictory}}` / `{{Disputed}}` 템플릿과 redirect 지침은 검색에서 나오지 않았다.

## 6. 자동 삭제 vs 보관(archival)/supersede: 논문과 실무자의 권고와 이유

### Takeaway
"오래됐다고 판정된 것"의 **자동 삭제는 근거가 지지하지 않는다**: 판정이 완벽하면 hard-drop이 +0.19~0.23의 이득이지만 판정 신뢰도가 낮으면 −0.18의 손실로 뒤집히고, 잘못 지우는 오류(false-drop)가 잘못 남기는 오류(false-keep)보다 유의하게 해롭다. 지지되는 것은 **현재 뷰에서는 숨기되 이력은 보존**이고, 제거가 정당화되는 대상은 틀렸거나 저품질인 기록에 한정된다.

### Cited Findings
- [측정]〔원문 확인〕 "When Should LLM Agents Forget?"(University of Florida; PDF 스탬프 2026-08-30; REALM 2026 워크숍판 존재): stale로 분류된 사실의 hard-filter는 resolver 오류가 질의에 필수적인 사실을 지울 때 정확도를 낮춘다. 3개 모델에서 통제된 민감도 개입 결과 hard-drop은 **완벽한 판정에서 +0.186~+0.230 이득 → 가장 낮은 신뢰도에서 −0.176~−0.181 손실**. "false-drop causes significantly greater degradation than false-keep, while a non-deleting baseline can still fail when incorrect labels steer generation." 102/102 고정 분할에서 단순 gate 0.655 vs 항상 hard-drop 0.641 vs 오라클 0.662. 권고: "Deletion should instead be treated as cost-sensitive: validate query-critical false-drop risk on matched data, or **default to label-free retention** when such validation is unavailable." — [arXiv 2611.17338](https://arxiv.org/abs/2611.17338), [ACL Anthology(REALM 2026)](https://aclanthology.org/2026.realm-1.16/)
- [측정]〔원문 확인〕 삭제 vs 병기의 층별 결과: 무효화=삭제는 현재값 질문에서 11:0 승, 과거 조회 질문에서 1:10 패 — [arXiv 2612.15556](https://arxiv.org/abs/2612.15556). 덮어써진 문장이 있어야 정답에 도달하는 문항이 MAB 262K 멀티홉의 1/3 — [arXiv 2610.09193](https://arxiv.org/abs/2610.09193)
- [측정·자체보고]〔원문 확인〕 반대 극단도 실패: 무효 표시 없는 append-only는 전면 반전에서 0.210으로 메모리 없음(0.309)보다 낮음; "revoked archive"로 옮기고 검색에서 빼는 TEPA는 0.950 — [TEPA, arXiv 2608.07429](https://arxiv.org/abs/2608.07429)
- [제안]〔원문 확인〕 삭제 대신 무효 표시를 택한 설계들: Zep `t_invalid` — [arXiv 2501.13956](https://arxiv.org/abs/2501.13956); Mem0g "marking them as invalid rather than physically removing them" — [arXiv 2504.19413](https://arxiv.org/abs/2504.19413); Mem++ 삭제 없는 superseded 표시 — [arXiv 2610.02002](https://arxiv.org/abs/2610.02002)
- [측정]〔원문 확인〕 Xiong et al.(2025-05, ACL 2026 게재로 검색됨): 에이전트는 유사 입력의 과거 기록을 그대로 따르는 experience-following을 보이고, 과거 기록의 오류가 누적되는 **error propagation**과 misaligned experience replay가 발생. selective addition + deletion 조합이 단순 누적 대비 "an average absolute performance gain of 10%"(v1 초록) — [arXiv 2505.16067](https://arxiv.org/abs/2505.16067)
- [코드 리뷰]〔원문 확인〕 점검된 6개 시스템은 병합·덮어쓰기를 자체 저장소에서 되돌릴 수 없거나 결정을 기록하지 않음(16개 셀 중 15개 부정) — [arXiv 2612.15556](https://arxiv.org/abs/2612.15556)
- [관행]〔검색 발췌〕 Google: 제거하거나 obsolete 표시 + 새 정보 위치 안내 — [SWE Book ch.10](https://abseil.io/resources/swe-book/html/ch10.html); 스타일 가이드는 죽은 문서 삭제를 권함 — [Google docguide](https://google.github.io/styleguide/docguide/best_practices.html). Wikipedia: 중복은 병합하고 출처 표기를 유지 — [Wikipedia:Merge and delete](https://www.Wikipedia.org/wiki/Wikipedia:Merge_and_delete)
- [관행, LLM Wiki 구현]〔검색 발췌〕 ktrysmt/llmwiki: stale·orphan은 "flagged only", **never deletes pages** — [ktrysmt/llmwiki](https://github.com/ktrysmt/llmwiki)
- [의견]〔검색 발췌〕 "old claim shouldn't just sit there with a note. The new one should explicitly supersede it. Linked, timestamped, old version preserved but marked stale" — [LLM Wiki v2 gist](https://gist.github.com/rohitg00/2067ab416f7bbe447c1977edaaa681e2)

### Inferences
- 두 종류의 "제거"를 구분하면 근거가 정리된다. (1) **대체된 사실**: 판정 오류 시 손실이 비대칭적으로 크고(false-drop > false-keep) 과거 시점 질문에 필요 → supersede/보관. (2) **틀렸거나 저품질인 기록**: 남겨 두면 복제·증폭 → 제거(Xiong et al.). git 추적 위키에서는 (2)도 `git rm` 커밋으로 이력에 남으므로 사실상 가역적 삭제다.
- **"보관"만으로는 부족하고 기본 탐색 경로에서 빼야 한다.** 옛 값이 검색·컨텍스트에 계속 올라오는 것이 append-only가 실패하는 이유다(TEPA, Mem0의 자인). 위키에서는 superseded 페이지를 `archive/`로 옮기거나 `status: superseded` + `superseded_by`를 달고 **index.md에서 제외**하면 TEPA의 "revoked archive"와 동치가 된다. MEME가 보여 주듯 질의 에이전트는 index가 가리키는 곳만 연다.
- 검증 데이터가 없으면 "label-free retention"이 기본값이라는 2611.17338의 권고는 개인 위키의 현실(판정 정확도를 재 볼 평가셋이 없음)에 그대로 해당한다 → **lint의 삭제·덮어쓰기 권한은 기본적으로 꺼 두는 것**이 근거에 맞다.
- 원 질문(오래된 지식을 LLM lint 배치로 관리하는 것이 맞는 방법인가)에 대한 근거 기반 답: **lint를 탐지·보고·제안에 쓰는 것은 타당하나, lint 배치가 단독으로 재작성·삭제까지 하는 구성은 근거가 지지하지 않는다.** 이유: ① 충돌 유형 분류 59~65%(CONFLICTS), ② 판정 오류 시 hard-drop이 손실로 반전(−0.18), ③ LLM 매칭 F1 76~98과 no-match 과선택, ④ 병합·덮어쓰기의 비가역성, ⑤ 프롬프트 지시만으로는 덮어쓰기 문제를 못 푼다(MAB Table 19). 보완할 세 가지: stale의 1차 신호는 LLM 판단이 아니라 **결정적 해시 비교**, 현재값 선택은 **결정적 날짜 비교**, 갱신 전파는 사후 lint가 아니라 **ingest 시점**(MEME).
- Karpathy gist가 비워 둔 세 지점에 대해 근거가 가리키는 기본값: 모순 해결 = 유형 분기(시점 차이는 최신 출처 우선 + supersede 표시, 견해 차이는 병기), lint = 보고 전용 + 사람 승인 후 적용, 옛 페이지 = 보관·redirect(삭제 아님).

### Gaps
- 장기 운영 중인 LLM 위키에서 삭제 정책과 supersede 정책을 **직접 비교한 실측 연구는 찾지 못했다.** 위 결론은 에이전트 메모리 벤치마크(대화·합성 사실)에서의 유추다.
- 보관 페이지 누적의 비용(검색 노이즈, index 비대)을 정량화한 자료는 찾지 못했다.
- 2611.17338은 단일 저자 프리프린트이며 102문항 규모의 테스트 분할이라 gate 대 hard-drop 차이(0.655 vs 0.641)는 작다.
- 제목만 확인하고 내용은 열지 못한 관련 프리프린트: DISCERN "Preserve at Write, Resolve at Read"(arXiv 2611.15729), "When Retrieval Is Not Enough: Obsolete Facts in Agent Memory"(arXiv 2610.36308), MemConflict(arXiv 2605.20926), "Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought"(arXiv 2610.30755) — 인용하려면 별도 확인 필요.
