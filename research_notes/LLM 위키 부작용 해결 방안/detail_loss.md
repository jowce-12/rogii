# LLM 위키 컴파일 시 세부 정보(숫자·각주·정확한 값) 손실 — 원인과 해결책

> **표기 규칙** (조사일 2026-12-18, 같은 날 원문 대조 패스 추가)
> - 증거 등급: **[측정]** 실험 수치 · **[제안]** 논문/글이 제시한 방법 · **[의견]** 근거 수치 없는 주장 · **[벤더 보고]** 판매사가 자체 보고한 수치
> - 접근 등급: **(원문검증)** arXiv PDF 본문에서 해당 수치·문구를 직접 확인(버전·쪽·표 번호 병기) · **(열람)** 웹 페이지(gist, GitHub README, 벤더 블로그)를 직접 열어 확인 · **(검색요약)** 검색 결과 요약으로만 확인, 원문 미대조
> - 원문 대조 방법: `arxiv.org`·`aclanthology.org`·`openreview.net` 은 이 세션에서 열리지 않아, arXiv 공식 Google Cloud Storage 미러(`storage.googleapis.com/arxiv-dataset/...`)에서 PDF를 받아 `pdftotext`로 추출해 대조했다. 링크는 정식 arXiv 주소로 적는다. 대조한 논문: ACE(2510.04618 v1·v3), RAPTOR(2401.18059v1), Dense X(2312.06648 v1·v3), ALCE(2305.14627v2), Wallat 외(2412.18004v1), 2609.23053v1, 2606.29251v2, Broken Telephone(2502.20258v2), HippoRAG 2(2502.14802v2).
> - 대조하지 **않은** 것(여전히 검색요약): GraphRAG 논문 승률, LightRAG, Dynamic Cheatsheet 수치, 일반화 편향 논문(2504.00025), arXiv 2611.29966, NodeRAG, LangChain/LlamaIndex 문서.
> - (열람) 인용문은 fetch 도구의 요약 모델을 거쳐 추출된 것이므로, 따옴표 안 문구가 원문과 미세하게 다를 수 있다. (원문검증) 인용문은 PDF 추출 텍스트 그대로다.

## 1. 누적 컨텍스트/메모리를 LLM이 반복 요약·재작성할 때의 정보 손실 — 연구는 무엇을 측정했고 어떤 해법을 제안하나?

### Takeaway
손실은 두 지점에서 생긴다: (a) 컴파일 1회차의 **누락**(요약이 각주·숫자를 버림 — LLM 위키에서 직접 측정됨), (b) 누적본을 **통째로 다시 쓰는** 반복 과정의 침식(ACE의 "context collapse" — AppWorld 사례 1건에서 18,282토큰→122토큰, 정확도 66.7→57.1로 무적응 기준선 63.7 아래로 추락). 제안된 해법의 공통분모는 "전체 재작성 금지, ID가 붙은 항목 단위 델타 추가 + 비-LLM 결정적 병합"이며, ACE 자체 ablation에서 증분 업데이트를 빼면 AppWorld 평균이 70.3→56.9로 떨어진다.

### Cited Findings

**현상 자체 (LLM 위키에서의 직접 측정)**
- **[측정, 단일 댓글 자체 보고]** Karpathy gist 댓글(hallaai, 2026-11-15): FinanceBench 공시 12건 등 1,914쪽 → 위키 403쪽으로 컴파일(약 $1, gemini-3.1-flash-lite), 정답 있는 질문 77개. 점수: 라우팅+fusion 검색+rerank+vision **0.89** / 문서 전체를 컨텍스트에 **0.88** / 위키 + 인용된 소스 5쪽 **0.79** / 고전 하이브리드 RAG **0.72** / 위키만 **0.64**. 위키-only에서 감점된 답 30개 중 **25개가 "정보가 위키에 없다"** 고 답함. "The footnote figure a FinanceBench question needs is exactly what a summary leaves out." lint는 구현하지 않았고 repo 링크 없음. (열람) — [Karpathy gist + comments](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- **[사실]** gist 본문(2026-04-04 생성; 다른 검색 결과는 04-03으로 표기): raw sources는 "immutable — the LLM reads from them but never modifies them"이고 source of truth, 위키는 LLM이 전적으로 소유, ingest 시 "A single source might touch 10-15 wiki pages", lint는 모순·stale claim·고아 페이지·누락된 상호참조를 점검. (열람) — [Karpathy gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- **[측정에 가까운 실무 관찰, 수치 미공개]** woliveiras(2026-12-11 댓글): 블로그 글 20편으로 실험, "Every lint made at least one wrong claim." 저가 모델 실행 한 번은 어떤 글이 다른 글을 잘못 묘사한 것을 "at face value and filed it as fact" 했고 이후 ingest가 그 위에 쌓였다(오류 복리). (열람) — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f). 해당 repo README: 6편/20편 런, Claude Opus 5.5 vs Haiku 5.5 동일 스키마, 발견 사항은 Sonnet 5.5가 블라인드 재검증; 한계로 "Each condition ran once", "There was no independent human annotator" 명시. README 자체에는 수치 없음(글은 초안 상태). (열람) — [woliveiras/llm-wiki-experiment](https://github.com/woliveiras/llm-wiki-experiment)

**ACE — brevity bias / context collapse** (Zhang 외; arXiv 2510.04618, v1 2025-10-06, v3 2026-03-29 = ICLR 2026 게재본)
- **[정의]** 초록: 기존 방식은 "brevity bias, which drops domain insights for concise summaries, and … context collapse, where iterative rewriting erodes details over time"에 시달린다. §2.2: brevity bias = "the tendency of optimization to collapse toward short, generic prompts"; context collapse = "arises when an LLM is tasked with fully rewriting the accumulated context at each adaptation step. As the context grows large, the model tends to compress it into much shorter, less informative summaries, causing a dramatic loss of information." (원문검증: v3 p.1 초록, p.3 §2.2) — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- **[측정, 사례 1건]** 붕괴 사례 — **수치 확인됨**: "at step 60 the context contained 18,282 tokens and achieved an accuracy of 66.7, but at the very next step it collapsed to just 122 tokens, with accuracy dropping to 57.1—worse than the baseline accuracy of 63.7 without adaptation." AppWorld 벤치마크의 case study이며 Dynamic Cheatsheet 실행에서 관찰된 것("While we highlight this through Dynamic Cheatsheet …, the issue is not specific to that method; rather, it reflects a fundamental risk of end-to-end context rewriting with LLMs"). 빈도가 아닌 **예시 1건**이고, 본문에 붕괴 빈도 추정치는 없다. (원문검증: v3 p.3 §2.2·Figure 2; v1도 동일 수치) — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- **[제안, 논문 서술]** 델타 업데이트와 병합: Curator가 교훈을 "compact delta entries, which are merged deterministically into the existing context by lightweight, non-LLM logic"로 합성(§3). 컨텍스트는 "structured, itemized bullets"의 모음이고 각 bullet은 "(1) metadata, including a unique identifier and counters tracking how often it was marked helpful or harmful; and (2) content"로 구성(§3.1). "Rather than regenerating contexts in full, ACE incrementally produces compact delta contexts." Grow-and-refine(§3.2): "bullets with new identifiers are appended, while existing bullets are updated in place (e.g., incrementing counters). A de-duplication step then prunes redundancy by comparing bullets via semantic embeddings" — 매 델타 후(proactive) 또는 컨텍스트 창 초과 시(lazy) 수행. **주의: 병합은 비-LLM이지만 중복 제거는 임베딩 유사도 기반**이라 순수 문자열 규칙은 아니다. (원문검증: v3 p.4–5 §3, §3.1, §3.2) — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618). 저자 README도 같은 설명(ID 예 `[str-00001]`, `helpful=X harmful=Y`). (열람) — [ace-agent/ace README](https://github.com/ace-agent/ace)
- **[측정, 저자 보고 — ablation]** 증분 업데이트의 효과(AppWorld test-normal, DeepSeek-V3.1, 오프라인 적응; TGC / SGC / 평균): ReAct 63.7 / 42.9 / 53.3 → ACE **증분 업데이트 없음** 67.3 / 46.4 / 56.9 → ACE **증분 업데이트 있음** 76.2 / 64.3 / 70.3. 부록은 이를 "removing delta updates leads to a large drop on AppWorld (-11.7% TGC and -27.8% SGC on test-normal)"(상대 감소율)로 요약. (원문검증: v3 p.20 Table 18, p.23 부록) — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- **[측정, 저자 보고]** ACE 성과 — **수치 확인됨**: 에이전트 평균 +10.6%(AppWorld, Table 1; 온라인·GT 라벨 없는 설정에서 최대 +17.1%), 금융 도메인 벤치마크 평균 +8.6%, 적응 지연 평균 −86.9%. Table 4: AppWorld 오프라인 GEPA 대비 지연 53,898초→9,517초(−82.3%), 롤아웃 1,434→357(−75.1%); FiNER 온라인 Dynamic Cheatsheet(CU) 대비 지연 65,104초→5,503초(−91.5%), 토큰 비용 $17.7→$2.9(−83.6%). (원문검증: v3 p.1, p.5–6, p.7 Table 1, p.9 Table 4) — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618). 주의: 이 수치는 "전략/휴리스틱 플레이북"의 과제 정확도이지, 문서 지식베이스의 사실 보존율을 측정한 것은 아니다.

**Dynamic Cheatsheet (ACE가 비교한 선행 방식)**
- **[사실, ACE 논문의 서술]** DC는 메모리를 통째로 다시 쓴다: "DC updates its memory by rewriting the cheatsheet as a whole, either by regenerating the full cheatsheet each step (DC-CU) or by writing a new summary from retrieved examples (DC-RS). With repeated full rewrites, the model tends to shorten and compress what was written before." (원문검증: ACE v3 p.23) — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- **[측정+제안]** Dynamic Cheatsheet(Suzgun 외, Stanford·Together AI, arXiv 2504.07952, 2025-04; EACL 2026 게재): 가중치 변경 없이 테스트 시점에 성공/실패를 추적해 휴리스틱·전략을 선택 저장. 메모리는 전체 트랜스크립트가 아니라 "concise, transferable snippets"로 자가 큐레이션. GPT-4o의 Game of 24 정확도 10%→99%(DC-RS; 모델이 찾은 Python 풀이기를 재사용한 효과), Claude는 GPQA-Diamond +9%, MMLU-Pro 공학·물리 +8%. (검색요약 — 원문 미대조) — [arXiv 2504.07952](https://arxiv.org/abs/2504.07952)

**반복 생성·요약 일반에 대한 연구**
- **[측정]** "LLM as a Broken Telephone: Iterative Generation Distorts Information"(Mohamed, Geng, Vazirgiannis, Shang; ACL 2025 main, arXiv 2502.20258, v2 2025-09-15): 번역 체인(영어→중간 언어→영어 반복) 중심 실험에 rephrasing 체인을 추가. 초록: "distortion accumulates over time, influenced by language choice and chain complexity. While degradation is inevitable, it can be mitigated through strategic prompting techniques." 주요 발견: 체인 복잡도(언어·모델 추가)가 커질수록 왜곡 증폭; "Although distortion is unavoidable, it can be mitigated through temperature control and restricted prompting". 온도 실험: 온도가 높을수록 사실·의미 열화가 커지고(1.0에서 가장 가파름), 극저온(1e-6)에서는 사실성이 처음 2회 반복에 약간 떨어진 뒤 안정; 덜 제약된 프롬프트일수록 반복에 따른 노이즈 누적이 큼. 사실성은 FActScore로 측정. 예시(Table 1, Llama-3.1-8B, 태국어 경유): "A lorry driver has been fined … writing off a passing car worth £50,000" → 100회 후 "A small car received a compensation of $50,000 …" — **숫자는 남고 통화·주체·의미가 바뀜**. (원문검증: v2 p.1 초록·Table 1, p.2 주요 발견, 온도 실험 단락·Figure 5, §6 Discussion and Conclusion) — [arXiv 2502.20258](https://arxiv.org/abs/2502.20258)
- **[측정, 프리프린트]** "When Summaries Distort Decisions: Information Fidelity in LLM-Compressed Financial Analysis"(Lee 외; arXiv 2606.29251, v2 2026-07-08 — **존재·주장 확인됨**): S&P 100 기업 FY2025 Q1–Q3의 10-Q MD&A(N=300)·실적발표 콜(N=297)을 약 4% 길이로 압축한 뒤 같은 판정 모델에 투자 판단을 시킴. Decision Flip 비율(MD&A / 실적 콜): 압축 없음(재독 노이즈 바닥) 11.0% / 8.8% → 단일 LLM naive 요약 **33.0% / 23.9%**, chunking 요약 37.0% / 31.6%, contextualization 21.3% / 22.2%, 토큰 가지치기 LLMLingua 53.0% / 50.8%, 두 모델 요약 병합(Integrator) 24.7% / 22.9%, 제안법 ACC(복수 후보 압축의 불일치를 원문과 대조 감사) **20.3% / 18.5%**. 진단: 탈맥락화("salient evidence is retained but separated from the caveats and contextual qualifiers") — 누락된 맥락 사실을 되돌려 넣으면 MD&A flip의 37%에서 원 판단이 복구(보일러플레이트·무작위 사실은 16–19%). 초록: 에이전트 시스템에서는 이런 손실이 "recur across intermediate steps and amplify". 동료심사 여부는 미확인. (원문검증: v2 p.1 초록, p.4, p.6 Table 2·add-back) — [arXiv 2606.29251](https://arxiv.org/abs/2606.29251)
- **[측정, 2차 자료 경유]** 과학 논문 요약의 일반화 편향(arXiv 2504.00025; 2차 블로그에 따르면 Royal Society Open Science 2025): 일부 모델에서 결론 범위를 제한하는 세부를 누락해 26~73%에서 과잉 일반화, 인간 요약자보다 약 5배; "원문에 충실하라"는 요청이 일부 모델에서 일반화 결론 가능성을 오히려 2배로 높임. (검색요약 — 원문 미대조) — [arXiv 2504.00025](https://arxiv.org/pdf/2504.00025), [memx 블로그](https://memx.app/blog/what-ai-summaries-leave-out/)
- **[의견/벤더 가이드]** Anthropic "Effective context engineering for AI agents"(2025-09-29): compaction의 위험 — "overly aggressive compaction can result in the loss of subtle but critical context"; 가장 안전한 형태는 tool result clearing; 컨텍스트가 길어지면 회상 정확도가 떨어지는 "context rot". (열람) — [Anthropic Engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

### Inferences
- hallaai 측정의 실패 양상은 환각이 아니라 **누락**(30건 중 25건이 "위키에 없음")이다. 따라서 1차 처방은 "요약을 더 잘 쓰기"가 아니라 "버려진 세부를 질의 시점에 다시 꺼낼 경로 확보"다(2절).
- LLM 위키의 ingest(소스 1건이 10~15쪽을 수정)는 페이지를 통째로 재생성하도록 구현하면 ACE가 말한 "monolithic rewrite"와 같은 구조가 된다. ACE의 처방을 위키로 옮기면: 페이지 전체 재작성 대신 **ID 붙은 사실 항목을 추가/수정하는 패치**, LLM은 델타만 생성하고 병합은 스크립트가 수행. 단, ACE의 수치(Table 18 포함)는 전략 플레이북 과제에서 나온 것이므로 위키 사실 보존에 대한 직접 증거는 아니다(유추).
- 2606.29251의 Table 2는 위키 컴파일과 가장 가까운 정량 근거다: 사실 자체는 그럴듯하게 남아도 단서·맥락이 떨어져 나가면 판단이 바뀌고(naive 33.0% vs 바닥 11.0%), **chunk 단위로 나눠 요약하면 오히려 악화**(37.0%)되며, 맥락을 붙이거나(21.3%) 복수 요약의 불일치를 원문과 대조하면(20.3%) 줄지만 바닥까지는 못 내려간다. → 요약만으로는 손실을 0으로 만들 수 없고 원문 접근 경로가 필요하다는 2절 결론과 부합.
- hallaai 실험은 저가 모델(flash-lite)로 1,914쪽→403쪽(약 4.7:1)을 $1에 압축했고 lint도 없었다. 손실 크기(0.88→0.64)는 컴파일 모델·압축률에 민감할 가능성이 높아, 0.64를 패턴의 고정 상한으로 읽으면 안 된다.
- Broken Telephone 결과(제약된 프롬프트·낮은 temperature로 완화)는 "원문 문구를 그대로 옮기는(verbatim) 추출"이 자유 요약보다 침식이 적을 것임을 시사한다. Table 1 예시처럼 숫자가 살아남아도 단위·주체가 바뀔 수 있으므로, 수치는 값·단위·대상·기간을 한 덩어리로 verbatim 보존해야 한다.

### Gaps
- Dynamic Cheatsheet 자체 논문과 일반화 편향 논문(2504.00025)은 원문 대조를 하지 않았다(검색요약 유지).
- "마크다운 위키에 N회 ingest를 거치면 특정 수치가 몇 % 살아남는가"를 직접 잰 연구는 찾지 못했다. 반복 침식의 근거는 ACE(플레이북)·번역/재서술 체인에서의 유추다.
- ACE 논문은 context collapse의 발생 빈도를 추정하지 않는다(사례 1건).
- woliveiras 실험의 정량 결과(`results/verification.md` 등)는 README에 없어 확인하지 못했다.

## 2. 컴파일된 요약과 원본 세부를 함께 검색 가능하게 유지하는 아키텍처와 보고된 이득

### Takeaway
측정이 있는 설계들은 모두 "요약 계층은 탐색·종합용, 원본 계층은 정답용"으로 **둘 다 인덱싱**한다: 위키에 인용 소스 5쪽만 붙여도 0.64→0.79(+0.15), RAPTOR는 요약 노드와 leaf 청크를 한 풀에서 검색(검색된 노드의 18.5~57%가 요약 노드), GraphRAG는 전역 질문은 커뮤니티 요약·개체 질문은 원문 청크로 분리한다. 반대로 LLM 생성 요약으로 검색 코퍼스를 확장/대체하면 단순 사실 질문에서 손해라는 측정이 있다(HippoRAG 2 Table 2: NQ F1이 임베딩 RAG 61.9 대비 RAPTOR 50.7, GraphRAG 46.9, LightRAG 16.6).

### Cited Findings

**위키 + 원본 병행 (가장 직접적인 증거)**
- **[측정, 단일 댓글]** 위키 only 0.64 → 위키 + 위키 페이지가 가장 많이 인용한 소스 5쪽 0.79(+0.15), 고전 하이브리드 RAG 0.72보다 높음. 문서 전체 투입 0.88, 라우팅+fusion+rerank+vision 0.89. n=77, 단일 실행, repo 미공개. (열람) — [gist 댓글 hallaai](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

**RAPTOR** (Sarthi 외; arXiv 2401.18059v1, 2024-01; ICLR 2024)
- **[제안]** 문서를 클러스터링·요약해 아래에서 위로 요약 수준이 다른 트리를 구성. 검색 전략 두 가지: tree traversal(층별로 top-k 선택)과 collapsed tree("collapses the tree into a single layer", 모든 층의 노드를 한꺼번에 평가). QASPER 20개 스토리 실험에서 "The collapsed tree approach consistently performs better" — 질문에 맞는 입도의 정보를 고를 수 있어서라고 설명; 2,000토큰 collapsed tree가 최선. (원문검증: v1 p.4–5, Figure 3; 그림 속 개별 수치는 추출하지 않음) — [arXiv 2401.18059](https://arxiv.org/abs/2401.18059). 저자 repo. (열람) — [parthsarthi03/raptor](https://github.com/parthsarthi03/raptor)
- **[측정, 저자 보고]** QuALITY — **수치 확인, 해석 주의**: "+20% 절대 정확도"는 RAPTOR+GPT-4 **82.6%** vs **기존 최고 기록** CoLISA(DeBERTaV3-large) **62.3%**의 비교(hard subset 76.2 vs 54.7)로, 같은 독해 모델에서 RAPTOR 유무를 비교한 값이 아니다. 같은 독해 모델 기준 이득은 작다: GPT-3 독해 시 RAPTOR 62.4 vs DPR 60.4 / BM25 57.3, UnifiedQA 독해 시 56.6 vs 53.9 / 49.9; 검색기별 RAPTOR 유무(UnifiedQA-3B, QuALITY 정확도) SBERT 54.9→56.6, BM25 49.9→52.1, DPR 53.1→54.7. (원문검증: v1 p.1 초록, p.8 Table 2, p.7–9 Table 4·Table 7) — [arXiv 2401.18059](https://arxiv.org/abs/2401.18059)
- **[측정]** collapsed-tree 검색에서 non-leaf(요약) 노드 비율 — **수치 확인됨**: "between 18.5% to 57% of the retrieved nodes come from non-leaf nodes." Table 18(DPR / SBERT / BM25): NarrativeQA 57.36% / 36.78% / 34.96%, QuALITY 32.28% / 24.41% / 32.36%, QASPER 22.93% / 18.49% / 22.76%. 즉 나머지 43~81.5%는 원문 leaf 청크. (원문검증: v1 p.22 부록 I.2, Table 18) — [arXiv 2401.18059](https://arxiv.org/abs/2401.18059)
- **[반론]** 2026년 논문(arXiv 2611.29966)은 더 엄격한 지표에서 RAPTOR의 flat 인덱스 대비 우위가 유의하지 않았다고 보고. (검색요약 — 원문 미대조) — [arXiv 2611.29966](https://arxiv.org/pdf/2611.29966). HippoRAG 2의 반론은 아래 항목 참조.

**Microsoft GraphRAG**
- **[사실, 공식 문서]** Local Search는 "combines relevant data from the AI-extracted knowledge-graph with text chunks of the raw documents" — 문서에 언급된 특정 개체 질문용. Global Search는 "all AI-generated community reports in a map-reduce fashion" 검색 — 데이터셋 전체에 관한 질문용, 자원 소모 큼. DRIFT는 local search에 커뮤니티 정보를 더해 후속 질문으로 확장. (열람) — [microsoft/graphrag docs/query/overview.md](https://github.com/microsoft/graphrag/blob/main/docs/query/overview.md)
- **[측정, 저자 보고]** "From Local to Global"(Edge 외, arXiv 2404.16130, 2024-04): 약 100만 토큰 코퍼스의 전역 sensemaking 질문에서 vector RAG 대비 comprehensiveness·diversity 대폭 개선. 2차 요약 기준 승률: comprehensiveness 72–83%(Podcasts)·72–80%(News), diversity 75–82%·62–71%. 반면 **directness는 vector RAG가 최고**. 검증은 코퍼스 2개·약 100만 토큰 규모. (검색요약 — 원문 미대조; 승률은 2차 블로그 경유, "inclusivity"로 표기되어 있어 용어 대조 필요) — [arXiv 2404.16130](https://arxiv.org/abs/2404.16130), [2차 요약(scrapbox)](https://scrapbox.io/nishio-en/From_Local_to_Global:_A_Graph_RAG_Approach_to_Query-Focused_Summarization)

**HippoRAG / HippoRAG 2** ("From RAG to Memory", Gutiérrez 외; arXiv 2502.14802, v2 2025-06-19; ICML 2025)
- **[제안+저자 주장]** HippoRAG(NeurIPS 2024, arXiv 2405.14831) = "RAG + Knowledge Graphs + Personalized PageRank". HippoRAG 2는 PPR에 "deeper passage integration"과 LLM의 온라인 활용을 더함. 저자 README: 오프라인 인덱싱 자원이 GraphRAG·RAPTOR·LightRAG보다 적음. (열람) — [OSU-NLP-Group/HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG)
- **[측정, 저자 보고]** 헤드라인 — **확인됨**: 초록 "achieving a 7% improvement in associative memory tasks over the state-of-the-art embedding model"; 서론 "an average 7 point improvement over standard RAG in associativity tasks while showing no deterioration and even slight improvements in factual memory and sense-making tasks". 비교 대상 임베딩 모델은 NV-Embed-v2(7B)(Table 2 캡션). Table 3 passage recall@5: NV-Embed-v2 → HippoRAG 2가 MuSiQue 69.7→74.7, 2Wiki 76.5→90.4, HotpotQA 94.5→96.3(세 multi-hop 평균 80.2→87.1, +6.9 — 평균은 조사자 계산), 단순 QA는 NQ 75.4→78.0, PopQA 51.0→51.7. (원문검증: v2 p.1 초록, p.2 서론, p.7 Table 3) — [arXiv 2502.14802](https://arxiv.org/abs/2502.14802)
- **[측정, 저자 보고 — 요약·구조 증강 방식의 단순 QA 열화]** 초록: 구조 증강 RAG들은 "performance on more basic factual memory tasks drops considerably below standard RAG". Table 2 QA F1(독해 Llama-3.3-70B, 구조 증강법은 모두 같은 LLM·NV-Embed-v2 사용; NQ / PopQA / 7개 벤치마크 평균): NV-Embed-v2 **61.9 / 55.7 / 57.0**, RAPTOR 50.7 / 56.2 / 48.8, GraphRAG 46.9 / 48.1 / 49.6, LightRAG 16.6 / 2.4 / 6.6, HippoRAG 55.3 / 55.9 / 53.1, HippoRAG 2 **63.3 / 56.2 / 59.8**. 원인 서술: "RAPTOR's performance deteriorates substantially on the simple and multi-hop QA tasks due to the noise introduced into the retrieval corpora by its LLM summarization mechanism"; GraphRAG·LightRAG는 KG로 검색 코퍼스 자체를 확장해 "LLM-generated noise"가 단일·multi-hop QA 성능을 떨어뜨린다고 설명(HippoRAG 2는 KG를 검색 보조에만 사용). (원문검증: v2 p.1, p.2–3, p.7 Table 2) — [arXiv 2502.14802](https://arxiv.org/abs/2502.14802). 주의: 경쟁 방법 수치는 HippoRAG 2 저자들의 재현 결과다.

**LightRAG**
- **[제안]** LightRAG(arXiv 2410.05779, 2024-10): dual-level 검색 — low-level은 특정 개체·관계의 정밀 정보, high-level은 넓은 주제·테마. GraphRAG와 달리 커뮤니티 탐지·요약을 하지 않고 개체-관계 그래프에서 멈춤. (검색요약 — 원문 미대조) — [arXiv 2410.05779](https://arxiv.org/html/2410.05779v3), [AWS Open Source Blog](https://aws.amazon.com/blogs/opensource/unified-knowledge-graph-rag-on-aws-graphrag-and-lightrag-on-one-stack/)
- **[측정, 2차 자료]** UltraDomain에서 NaiveRAG·GraphRAG·HyDE·RQ-RAG를 comprehensiveness·diversity·empowerment로 이겼다는 2차 요약(원 논문 표 미대조). 비용 반론: NodeRAG 논문은 LightRAG 기본 설정이 naive 검색보다 검색 토큰을 더 쓴다고, AWS 글은 쿼리당 비용이 정확도 경쟁력 있는 전략 중 최상위권이라고 보고. 사실 QA에서는 위 HippoRAG 2 Table 2의 낮은 재현 점수(평균 F1 6.6)와 대비된다. (검색요약) — [Medium 요약](https://medium.com/accelerated-analyst/lightrag-a-better-approach-to-graph-enhanced-retrieval-augmented-generation-0ac9e7bf9b74), [NodeRAG arXiv 2504.11544](https://arxiv.org/pdf/2504.11544)

**Anthropic Contextual Retrieval (원본 청크 쪽을 강화하는 방법)**
- **[벤더 보고]** (2024-09-19) 청크마다 문서 전체를 보고 생성한 50–100토큰 맥락 문장을 앞에 붙여 임베딩·BM25 인덱싱. top-20 검색 실패율(1 − recall@20): 기준 5.7% → Contextual Embeddings 3.7%(−35%) → + Contextual BM25 2.9%(−49%) → + reranking 1.9%(−67%). 초기 150개 검색 후 reranker로 20개. 일회성 비용 문서 100만 토큰당 $1.02(프롬프트 캐싱 전제; 800토큰 청크·8k 문서 가정). 프롬프트 요지: "Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk." (열람) — [Anthropic: Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- **[벤더 권고]** 지식베이스가 200,000토큰(약 500쪽) 미만이면 RAG 없이 **전체를 프롬프트에 넣어라**; 프롬프트 캐싱으로 지연 2배 이상 단축·비용 최대 90% 절감. (열람) — [Anthropic: Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)

**명제(claim) 단위 인덱싱**
- **[측정, 저자 보고]** Dense X Retrieval(Chen 외; arXiv 2312.06648, v1 2023-12-11, v3 2024-10-04 = EMNLP 2024 게재본) — **버전 불일치 확인됨**: passage 대비 Recall@20 평균 이득이 비지도 retriever는 두 버전 모두 **+10.1**, 지도 retriever는 **v1 +2.2 → v3(게재본) +2.7**. 인용은 게재본 기준 **+10.1 / +2.7**이 맞다. 추가 확인(v3): 비지도 SimCSE·Contriever의 Recall@5 평균 +12.0·+9.3(상대 35.0%·22.5%), 지도 retriever는 이득이 더 작음; 하류 QA(LLaMA-2-7B 독해)에서 명제 사용 시 EM@500이 SimCSE·Contriever·DPR·GTR 각각 +4.1·+3.2·+2.7·+2.8; 이득은 100–200단어(≈명제 10개·문장 5개·passage 2개) 예산에서 최대. (원문검증: v1 p.2; v3 p.2, p.5, p.7) — [arXiv 2312.06648](https://arxiv.org/abs/2312.06648)

**요약으로 찾고 원문을 돌려주는 이중 인덱스 (프레임워크 패턴)**
- **[제안, 측정 없음]** LangChain MultiVectorRetriever: 원본 문서는 docstore에, 요약 등 파생물은 vector store에 임베딩해 두고 공유 ID로 연결 — 요약에 히트하면 **원본 문서 전체를 반환**. LlamaIndex Document Summary Index: 문서별 요약과 그 문서의 모든 노드를 함께 저장하고, 요약으로 관련 문서를 고른 뒤 원 노드를 사용. (검색요약) — [LangChain multi_vector docs](https://python.langchain.com/docs/how_to/multi_vector), [LlamaIndex blog: Document Summary Index](https://www.llamaindex.ai/blog/a-new-document-summary-index-for-llm-powered-qa-systems-9a32ece2f9ec)

### Inferences
- 질문 유형별 라우팅이 핵심이다: **정확한 값 조회**(FinanceBench류)는 원본 계층에서 답해야 하고, **전역 종합·탐색**은 요약 계층이 유리하다. GraphRAG(directness는 vector RAG 우위 — 미대조), HippoRAG 2 Table 2(요약·그래프로 코퍼스를 확장한 방식들이 NQ에서 임베딩 RAG보다 11~45점 낮음), hallaai(위키 only 최하위)가 같은 방향을 가리킨다.
- RAPTOR의 "20%"는 종전 SOTA 대비 수치이고 같은 독해 모델 기준 요약 트리의 순이득은 약 2점이다. 요약 계층의 가치는 "정답률 급등"이 아니라 "적절한 입도 선택"(검색 노드의 18.5~57%가 요약) 정도로 읽는 것이 안전하다.
- 마크다운 위키에 가장 싸게 적용할 수 있는 것은 hallaai식 "**인용 따라가기**": 위키 페이지가 가리키는 소스 페이지 상위 N개를 답변 컨텍스트에 추가(+0.15). 이는 LangChain/LlamaIndex의 "요약으로 검색, 원문으로 합성" 패턴과 동일한 구조다.
- 그래도 0.79 < 0.88(전체 문서)·0.89(풀 검색 파이프라인)이므로, 인용 따라가기만으로는 부족하고 원본 청크에 대한 독립 인덱스(하이브리드 BM25+임베딩, contextual prefix, rerank)가 추가 이득을 준다고 볼 수 있다. 위키 페이지 요약을 원본 청크의 "contextual prefix"로 재활용하는 것은 자연스러운 조합이나, 이 조합 자체를 잰 측정은 찾지 못했다(추정).
- 코퍼스가 20만 토큰 미만이면 위키는 답변 소스가 아니라 사람용 탐색 뷰로만 쓰고, 정확값 질문은 원본 전체를 컨텍스트에 넣는 편이 측정상(0.88) 가장 단순하고 강하다.
- 명제 단위 인덱싱은 "숫자 하나가 요약에 묻히는" 문제에 대한 검색 측 처방(사실 단위를 독립 검색 단위로)인데, 지도 retriever에서는 이득이 작다(Recall@20 +2.7). 강한 임베딩/하이브리드 검색을 이미 쓰면 효과가 제한적일 수 있다.

### Gaps
- GraphRAG 논문 승률, LightRAG 논문 표, arXiv 2611.29966은 원문 대조를 하지 않았다(검색요약 유지).
- 이 아키텍처들을 **같은 벤치마크에서 마크다운 위키와 직접 비교**한 연구는 찾지 못했다. hallaai 댓글이 유일하며 재현 자료가 없다.
- RAPTOR Figure 3(collapsed tree vs tree traversal)의 개별 수치와 GraphRAG local search의 정량 성능은 확인하지 못했다.
- hallaai의 최상위 구성(0.89, routing + fusion + rerank + vision)의 구현 세부는 공개되지 않았다.

## 3. 출처·인용: claim 단위 인용이 정확도/검증 가능성을 높인다는 증거

### Takeaway
"모델이 직접 쓴 인용"은 신뢰할 수 없다는 측정은 확인된다(ALCE: ELI5에서 ChatGPT·GPT-4 생성물의 약 50%가 인용 구절로 완전히 뒷받침되지 않음; Wallat 외: 문장 조각만 심어 둔 문서를 인용하는 사후 합리화가 조건에 따라 12~57%; 2026년 재현: Wikipedia 기반 데이터셋에서 약 14%). 반면 "인용이 답의 정확도를 올린다"는 증거는 벤더 자체 보고(Anthropic Citations: recall 정확도 최대 +15%, 고객사 소스 환각 10%→0%)와 hallaai의 인용 따라가기(+0.15) 정도로 얇다. 따라서 인용은 **검증·재조회 경로**로 설계하고, 가능한 부분은 코드로 강제해야 한다.

### Cited Findings
- **[측정]** ALCE "Enabling Large Language Models to Generate Text with Citations"(Gao, Yen, Yu, Chen; arXiv 2305.14627v2; EMNLP 2023) — **50% 확인됨**: 초록 "on the ELI5 dataset, even the best models lack complete citation support 50% of the time"; 서론 "on the ELI5 dataset, around 50% generations of our ChatGPT and GPT-4 baselines are not fully supported by the cited passages." 지표 정의: citation recall은 문장(statement)별로, 인용이 하나 이상 있고 NLI 모델이 "인용 구절들을 이어 붙인 것이 그 문장을 함의한다"고 판정할 때만 1, 응답 내 평균; citation precision은 무관한 인용 식별. 즉 50%는 NLI 자동 판정 기준이다(저자들은 인간 평가와의 상관을 보고). (원문검증: v2 p.1 초록, p.2 서론, 지표 정의 절) — [arXiv 2305.14627](https://arxiv.org/abs/2305.14627)
- **[측정]** "Correctness is not Faithfulness in RAG Attributions"(Wallat, Heuss, de Rijke, Anand; arXiv 2412.18004v1, 2024-12-23) — **57%와 조건 확인됨**: 인용 *correctness*(인용 문서가 문장을 뒷받침하는가)와 *faithfulness*(모델이 실제로 그 문서에 의존했는가)를 구분. 실험 조건: Cohere **Command-R+**(“RAG-optimized”) 단일 모델, NaturalQuestions 1,444문항, 4단계 적대적 절차 — (i) 인용 달린 답 생성 → (ii) 답 속 짧은 statement(평균 2–4토큰, 예: "Emperor penguin")를 다른 문서 끝에 덧붙임 → (iii) 재생성 → (iv) 그 조작 문서를 인용하는지 관찰. 결과(동일 statement가 재생성된 63–70% 사례 기준): 무작위 문서에 심으면 **12%(116/936)**, 관련 있으나 원래 인용되지 않은 문서에 심으면 **57%**, 다른 이유로 인용됐던 문서에 심으면 **55%**가 조작 문서를 인용. 초록의 "up to 57% of the citations"는 이 최악 조건의 값이며 일반적인 인용 오류율이 아니다. (원문검증: v1 p.1 초록, p.10–11 Setup·Experiments·Results 단락, Fig. 3) — [arXiv 2412.18004](https://arxiv.org/abs/2412.18004)
- **[측정, 후속 재현]** "Attributable Post-Rationalization in RAG Citations: A Controlled Reproduction and an RLVR Comparison"(Khan, Bhuyan, BUET; arXiv 2609.23053v1, 2026-09-19 — **존재·주장 확인됨**): 통제 조건을 추가한 재현. 기준 모델의 사후 합리화 귀속 비율(REL-UNCITED 조건): NQ 14.0%, QAMPARI 9.1%, HAGRID 14.8%, RAGTruth 2.9%(95% 구간 모두 0 제외) — "on Wikipedia-based questions roughly one citation in seven is unfaithful." 정답 보상으로 학습한 RLVR 검색 에이전트 3종(Search-R1, ReSearch, R-Search)은 기반 모델과 같은 비율이며 하나는 소폭 악화: "RLVR does not fix it." 무료 Kaggle T4 GPU 규모의 실험이고 동료심사 여부는 미확인. (원문검증: v1 p.1 초록, p.2, p.6 Table 4 서술) — [arXiv 2609.23053](https://arxiv.org/abs/2609.23053)
- **[벤더 보고]** Anthropic Citations API(claude.com 블로그; 페이지 표기 날짜는 요약 모델 추출 기준 2025-06-23, "Now available in Amazon Bedrock (June 30, 2025)" 업데이트 표기 — 최초 발표일은 재확인 필요): PDF·plain text 소스를 **문장 단위로 청킹**해 질의와 함께 모델에 전달(사용자 정의 청크도 가능), 응답이 소스의 구체 구절을 참조. 내부 평가에서 내장 인용이 "outperform most custom implementations, increasing recall accuracy by up to 15%"(방법론 미공개). 인용된 원문 텍스트 자체는 출력 토큰으로 과금되지 않음. (열람) — [Introducing Citations on the Anthropic API](https://claude.com/blog/introducing-citations-api)
- **[벤더 보고, 고객 인용]** Endex CEO: "we reduced source hallucinations and formatting issues from 10% to 0% and saw a 20% increase in references per response." (열람) — [Introducing Citations on the Anthropic API](https://claude.com/blog/introducing-citations-api)
- **[측정, 단일 댓글]** 인용을 **검색 포인터**로 쓴 효과: 위키 페이지들이 가장 많이 인용한 소스 5쪽을 추가하면 0.64→0.79. (열람) — [gist 댓글 hallaai](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- **[의견/실무 설계, 측정 없음]** frankchu91(2026-12-06, MindBase): 인용 태그를 `source` vs `wiki`로 구분하고 검색을 2계층으로 분리; `[@path]` provenance 인용은 **모델이 아니라 코드가** 삽입. "the compiled page is the map; the number lives in the thing it cites." (열람) — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- **[의견/실무 설계]** gimalay(2026-11-15, iwe 저자임을 밝힘): 페이지가 아니라 **표의 셀**을 인용하라; 숫자는 소스 파일에 두고 "the agent reads the value instead of a summary of it." (열람) — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f), [iwe-org/iwe](https://github.com/iwe-org/iwe)
- **[의견/도구]** NDOTO-G(2026-12-03): 섹션별 해시를 넣은 doc.html로 원본 변경을 감지; "The wiki's health check said everything was fine."(LLM lint가 못 잡은 사례 주장). gowtham0992: `lnk stale --wiki` lint가 "written before a raw file they rest on was edited" 페이지를 표시. (열람, 댓글만; 링크된 사이트는 미열람) — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

### Inferences
- 증거의 무게는 "인용 = 정확도 향상"보다 "모델 작성 인용 = 검증 필요"쪽에 있다. 위키에서는 (i) 어떤 raw 파일을 ingest 중인지 파이프라인이 이미 알고 있으므로 **문서 수준 provenance는 코드로 스탬프**하고, (ii) claim↔span 수준은 **verbatim 인용문을 요구한 뒤 raw 파일에 대한 문자열 일치로 기계 검증**하는 것이 post-rationalization을 구조적으로 차단하는 방법이다(Anthropic Citations의 문장 청킹+구절 포인터와 같은 원리). 이 조합의 위키 내 효과를 잰 측정은 없다(제안).
- Wallat 외의 실험은 "짧은 표면 문자열이 들어 있기만 하면 그 문서를 인용한다"는 토큰 매칭 성향을 보여준다. 따라서 문자열 일치 검증은 **짧은 키워드가 아니라 값+단위+주변 문맥을 포함한 충분히 긴 인용문**에 대해 해야 의미가 있다(조사자 추론).
- hallaai의 +0.15는 인용의 실질 가치가 "신뢰 표시"가 아니라 "원본으로 되돌아가는 주소"임을 보여준다. 그러므로 인용 해상도(페이지 < 섹션 < 줄/표 셀)가 높을수록 재조회 비용이 줄어든다는 gimalay의 주장은 방향상 타당하나 측정은 없다.
- LLM lint만으로는 인용 무결성을 보장하지 못한다(woliveiras: 모든 lint가 틀린 주장을 최소 1건; NDOTO-G 사례). 해시·mtime·문자열 일치 같은 **결정적 검사**를 LLM lint 앞단에 두는 것이 합리적이다.

### Gaps
- 코드 강제 인용 vs 모델 작성 인용을 통제 비교한 공개 실험은 찾지 못했다(Anthropic의 "+15%"는 방법론 미공개 벤더 수치).
- Attributed QA(Bohnet 외) 및 의료 분야 SourceCheckup류 연구는 이번 검색에서 결과를 확보하지 못해 인용하지 않았다.
- Wallat 외·2609.23053은 특정 모델·적대적 조작 조건의 수치여서, 일반 RAG/위키 운영에서의 인용 불충실 비율로 일반화할 수 없다.
- Anthropic Citations 블로그의 최초 게시일이 불확실하다(추출값 2025-06-23; 조사자 기억으로는 2025년 1월 출시였을 가능성 — 미검증).

## 4. 마크다운 위키에서 손실을 줄이는 페이지 설계 관행

### Takeaway
실무자들의 수렴점은 "**위키는 지도, 숫자는 원본에**"다: 위키 페이지는 탐색·종합 계층으로 두고 정확한 값은 인용된 원본(가능하면 섹션·줄·표 셀 단위)을 열어 읽게 한다. 다만 측정으로 뒷받침되는 것은 "인용 소스 추가(+0.15)"와 "소규모면 전체 문서 투입(0.88)"뿐이고, verbatim 인용·핵심 수치 표·coverage 태그 같은 세부 관행은 아직 제안/자체 보고 수준이다.

### Cited Findings
- **[사실]** 패턴 원문 자체가 raw sources를 불변의 source of truth로 규정하고, index.md는 "a catalog of everything in the wiki"(페이지별 링크+한 줄 요약, 질의 시 가장 먼저 읽음), log.md는 append-only 기록으로 둔다. (열람) — [Karpathy gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- **[측정, 단일 댓글]** 위키만으로 답하면 0.64, 인용 소스 5쪽을 함께 읽으면 0.79, 문서 전체면 0.88 — "값은 소스에서 읽어라" 라우팅의 정량 근거. (열람) — [gist 댓글 hallaai](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- **[의견]** gimalay: 위키는 지도이며 숫자는 소스 파일에 남긴다; 페이지가 아니라 표 셀을 인용. frankchu91: "the compiled page is the map; the number lives in the thing it cites", 인용을 `source`/`wiki`로 태깅하고 provenance는 코드가 삽입. (열람) — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- **[자체 보고, 방법 미기재]** ussumant/llm-wiki-compiler(Claude Code 플러그인, 2026-04경): 각 아티클에 기여 파일 백링크가 있는 **Sources 섹션**; **coverage 태그** high(소스 5개 이상)/medium(2–4)/low(0–1) — low 섹션은 에이전트에게 아티클에 나열된 raw 소스를 읽도록 지시; 시간 민감 주제는 날짜 접두 bullet, 18개월 넘은 주장에 ⚠️. 저자 주장: 위키가 raw 내용의 "~90%"를 포착(약 10% 격차 인정), 스팟체크 "10/10 key facts accurately synthesized"(표본·검증자 미기재), 토큰 약 79K→8.5K(세션 시작)·약 8,000→600(질문당)로 89% 절감(같은 페이지의 다이어그램은 84%로 불일치; 1,183파일 프로젝트 1개 기준). (열람) — [ussumant/llm-wiki-compiler](https://github.com/ussumant/llm-wiki-compiler)
- **[벤더 가이드/의견]** Anthropic(2025-09-29): just-in-time 컨텍스트 — 에이전트가 "lightweight identifiers (file paths, stored queries, web links, etc.)"만 유지하고 필요할 때 데이터를 로드; 일부만 미리 불러오는 hybrid 전략은 "contexts with less dynamic content"에 더 적합할 수 있음; 구조화된 노트를 컨텍스트 밖에 써 두고 나중에 다시 불러오는 방식 권장. (열람) — [Anthropic Engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- **[벤더 권고]** 20만 토큰 미만 지식베이스는 통째로 프롬프트에(프롬프트 캐싱). (열람) — [Anthropic: Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- **[제안+측정]** ACE식 항목 단위 구조: 고유 ID와 카운터가 붙은 bullet, 새 ID는 append·기존 항목은 제자리 갱신, 비-LLM 결정적 병합 — 페이지 통째 재작성 대신. AppWorld ablation에서 증분 업데이트 유무로 평균 70.3 vs 56.9. (원문검증: ACE v3 p.4–5, p.20 Table 18) — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- **[측정, 프리프린트]** 금융 문서 압축에서 맥락을 붙인 요약(contextualization)은 판단 뒤집힘을 33.0%→21.3%(MD&A)로 줄였고, chunk 단위 요약은 37.0%로 악화, 복수 모델 요약의 불일치를 **원문과 대조 감사**하면 20.3%. (원문검증: 2606.29251v2 p.6 Table 2) — [arXiv 2606.29251](https://arxiv.org/abs/2606.29251)
- **[의견/도구 — 인접 문제(낡음·중복·덮어쓰기)]** sassarini-marco: 대체 관계 문서 사이에 "update arc" 링크를 기록해 "an answer that reads the old note also reads the new one"; LucasAlvarezS: 노트별 validity 필드, "Replaced decisions leave the context but keep their history"; floriantriclin: "an edit must carry the version it read, so a stale one is refused"(조용한 덮어쓰기 방지); CTISLES: 구조 lint(이름 변경으로 생긴 죽은 링크) — 구조만 검사하고 진위는 검사 안 함; HagaiHen: `/dream` 패스가 같은 개념의 다른 이름 페이지를 묶어 **사람 승인** 하에 병합 제안. (열람, 댓글만) — [gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- **[의견]** 실무자 비평(averageaksel Substack): 위키를 source of truth로 삼으면 그것은 "an LLM-generated page with no provenance, no authority, no freshness policy, no permissions"가 된다. (검색요약) — [Substack 분석](https://averageaksel.substack.com/p/karpathys-llm-wiki-full-analysis)
- **[측정에 가까운 관찰]** LLM lint 자체가 오류를 만든다: "Every lint made at least one wrong claim"(20편 실험). (열람) — [gist 댓글 woliveiras](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

### Inferences
(아래는 위 증거를 조합한 조사자의 설계 제안이며, 항목별 효과를 직접 잰 측정은 없다.)
- **답변 규칙을 스키마(CLAUDE.md/AGENTS.md)에 명문화**: "숫자·날짜·단위·인용문·각주가 필요한 질문은 위키 값으로 답하지 말고, 페이지의 Sources가 가리키는 raw 파일의 해당 구간을 열어 읽고 답한다. 위키에 없다고 답하기 전에 반드시 raw를 검색한다." hallaai의 감점 30건 중 25건이 "위키에 없음" 응답이었으므로 이 규칙 하나가 손실의 대부분을 겨냥한다.
- **페이지 템플릿**: (1) 산문 요약, (2) `핵심 수치` 표 — 값·단위·기간·조건을 raw에서 **verbatim**으로 옮기고 행마다 `raw/파일#섹션(또는 줄 범위·표 셀)` 포인터, (3) 코드가 스탬프한 `Sources` 목록, (4) coverage/신뢰 태그. 수치 표와 인용문은 lint 단계에서 raw 파일에 대한 문자열 일치로 기계 검증(불일치 시 실패).
- **쓰기 방식**: ingest가 페이지를 재생성하지 않고 ID가 붙은 사실 항목을 append/patch(ACE 델타), 병합은 스크립트. 요약 산문만 필요 시 재작성하되 수치 표는 재작성 대상에서 제외.
- **요약에는 단서·조건을 함께 싣기**: 2606.29251의 탈맥락화 진단에 따르면 수치만 남기고 caveat을 떼면 해석이 바뀐다. 수치 표의 "조건/단서" 열을 필수로 두는 근거가 된다(위키에서의 효과는 미측정).
- **이중 검색**: index.md→위키 페이지(탐색) + raw 청크에 대한 별도 하이브리드 인덱스(정답). 소규모(<20만 토큰)면 인덱스 없이 raw 전체 투입.
- **회귀 테스트**: hallaai처럼 정답이 있는 소형 질문 세트(수십 개, 각주·표 값 위주)를 만들어 "위키 only / 위키+인용 소스 / 전체 문서" 3조건을 주기적으로 채점 — 세부 손실을 lint(구조 점검)와 별개로 수치로 추적.
- lint는 (a) 결정적 검사(해시·mtime·링크·인용문 일치)와 (b) LLM 판단(모순·stale)을 분리하고, (b)의 지적은 raw와 대조해 확인된 것만 반영(woliveiras README의 재현 지침 "Check every reported problem against the post before counting it"와 같은 원칙).

### Gaps
- verbatim 인용, 핵심 수치 표, 줄/섹션 단위 링크, coverage 태그 각각이 손실을 얼마나 줄이는지에 대한 **통제 측정은 찾지 못했다**. 현재 근거는 hallaai 단일 댓글(재현 자료 없음)과 도구 저자들의 자체 보고·의견이다.
- hallaai 실험은 컴파일 모델이 저가형(gemini-3.1-flash-lite)이고 lint 미구현·단일 실행이어서, 상위 모델·lint 포함 시 위키 only 점수가 얼마나 오르는지는 알 수 없다.
- woliveiras 블로그 글(초안)과 doc.html·iwe·MindBase 등 링크된 실무 자료 본문은 열지 못했다(댓글 수준 확인).
- "LLM Wiki 패턴의 유일한 실제 벤치마크"라고 소개된 ussumant/llm-wiki-compiler의 수치는 방법이 기재되지 않은 자체 스팟체크이며 페이지 내에서도 수치가 서로 어긋난다(89% vs 84%, 1,183파일 vs 383파일) — 독립 평가로 볼 수 없다.
