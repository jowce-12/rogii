# LLM Wiki 패턴의 독립 평가·비판·구현 사례와 규모별 손익 (full context vs RAG vs 컴파일된 위키)

> 조사일 2026-12-18. **출처 검증 수준 표기**
> - **[열람]** = 해당 페이지를 WebFetch로 직접 열어 확인 (github.com, gist.github.com, anthropic.com, platform.claude.com).
> - **[열람: PDF]** = arXiv 논문 PDF를 공식 GCS 미러(storage.googleapis.com/arxiv-dataset)에서 내려받아 본문 텍스트로 수치를 직접 대조. 링크는 arxiv.org 정식 주소로 표기.
> - **[검색요약]** = 웹 검색 도구가 돌려준 해당 URL의 요약/스니펫만 확인(본문 미열람 — woliveiras.com, substack, x.com, medium 등은 이 세션 네트워크에서 차단). 수치는 원문 대조 전까지 잠정.
> - 증거 유형: **(측정)** 논문/제3자 측정, **(자가보고 측정)** 본인 코퍼스·본인 도구로 측정, **(제안)**, **(의견)**, **(벤더 주장)**, **(내 계산)** = 인용 수치로 내가 산술한 값.
> - 주의: 검색요약이 틀린 사례를 PDF 대조에서 1건 발견했다(Cochran 논문의 "위키가 구축이 더 쌌다" → 실제는 정반대). [검색요약] 항목은 같은 위험이 있다.

## 1. 2026년 4~12월에 LLM Wiki 패턴을 평가·비판한 글/저장소/논문 (설정·규모·모델·결과·실패 양상·수정)

### Takeaway
통제 비교는 소수·소규모지만 방향이 일치한다: 컴파일된 위키는 **교차 문서 질문**에서 단일 라운드 RAG보다 낫고(9.96 vs 9.49; 9.75 vs 3.50), **단일 사실·정밀 질문**에서는 컴파일이 버린 세부 때문에 원문 전체 투입이나 좋은 RAG에 진다(위키만 0.64 vs 문서 전체 0.88; blind 컴파일 2.14–2.32 vs 원문 3.46). 측정으로 뒷받침되는 수정책은 ① 위키와 함께 위키가 인용한 원문을 읽히기(0.64→0.79), ② 누락 사실을 진단해 재컴파일하는 루프(손실의 약 80% 회복, 단 held-out에서는 축소), ③ 문서 단위 증분 ingest, ④ 프롬프트가 아닌 권한 차단으로 에이전트를 위키 안에 두기다.

### Cited Findings

**A. gist 댓글에 인용된 수치의 원본 추적**

- (원 패턴) gist는 index.md가 "moderate scale (~100 sources, ~hundreds of pages)"에서 잘 동작하고, 커지면 qmd(BM25/벡터 하이브리드 + LLM 재순위) 같은 검색을 붙이라고 하며, lint는 모순·낡은 주장·고아 페이지·누락 교차참조를 점검한다고 적는다. [열람] — [Karpathy gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (자가보고 측정) **"The wiki saved context only at scale. At 6 posts, it saved nothing"** 의 출처는 gist 댓글 woliveiras (2026-12-11). 설정: Claude Code, ingest마다 새 서브에이전트, Claude Opus 5.5와 Haiku 5.5, 기술 블로그 6편 → 20편. 20편에서 위키 답변은 "29% of the tokens of reading every post"(Opus), ingest 비용은 "after about 12 questions" 회수. 제3 모델이 블라인드로 오류 13건 확인. 교차 글 문제는 Opus 9건 중 8건, Haiku 4건; 오류는 둘 다 13건 중 9건. 프롬프트만으로는 에이전트를 위키 안에 묶어둘 수 없었다. 댓글이 글(woliveiras.com/posts/exploring-the-llm-wiki/)과 저장소를 링크. [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (자가보고 측정) 위 실험 원자료(Opus, 20편): ingest 합계 **2,260,282 토큰 / 4,017초 / 도구호출 332회**(글당 약 113k 토큰·약 201초). 사후 작업: Q1 위키 78,268 토큰, Q2 위키 80,441, Q1 control 105,352, **Q1 control v2 (full read) 266,000**, lint 103,097 토큰(127초). [열람] — [pilot20-opus-metrics.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/pilot20-opus-metrics.md)
- (자가보고 측정) 같은 실험(Haiku, 20편): ingest 합계 2,855,105 토큰 / 4,226초 / 도구호출 648회(합계는 페이지의 행을 더한 값). Q1 위키 123,723, Q2 위키 106,753, Q1 control(원문 20편) 270,100, control v2(full read) 275,150, lint 161,725 토큰. 실패 기록: 여러 ingest에서 `git status` 시도 거부(글 1,6,7,8,10,13,19), 위키 밖 쓰기 거부(글 13), 위키 밖 임시 스크립트 작성 후 삭제(글 16), Bash 호출 거부(글 18). [열람] — [pilot20-haiku-metrics.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/pilot20-haiku-metrics.md)
- (자가보고 측정) 검증 집계: 20편 코퍼스 문제 94건 = 오류 13, 무출처 주장 4, 추론 공백 36, 참조 형식 41 (교차 글 플래그 9건은 다른 범주와 중복). 6편 코퍼스 34건(오류 5). 탐지율(ingest+lint+위키 노트 합산, lint 단독 아님) 20편: 오류 Opus 9/13·Haiku 9/13, 교차 글 **Opus 8/9·Haiku 4/9**, 참조 형식 Opus 33/41·Haiku 22/41, 추론 공백 Opus 18/36·Haiku 21/36. 후보 판정(저자 검토 전) 20편: Opus 97건 중 "문제 아님" 22·"확인 불가" 14, Haiku 83건 중 "문제 아님" 21·"확인 불가" 14. Haiku 6편 실행에서는 ingest가 사실로 써 넣은 잘못된 주장을 lint만이 잡았다. [열람] — [results/verification.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/results/verification.md)
- (저자가 밝힌 한계) "Each condition ran once, so there is no measure of variance between runs." / "There was no independent human annotator." / 토큰 합계가 입력·출력을 구분하지 않아 비용은 정가 기준 범위로만 제시 / 어떤 모델도 보고하지 않은 문제는 집계에 없음. 검증은 Claude Sonnet 5.5가 블라인드로 수행. [열람] — [llm-wiki-experiment README](https://github.com/woliveiras/llm-wiki-experiment)
- (자가보고 측정, 문서 RAG 파이프라인 보유자) **0.64 / 0.72 / 0.88** 의 출처는 gist 댓글 hallaai (2026-11-15), 제목 "Tried the LLM Wiki pattern against a measured document-RAG pipeline: compiled wiki loses on precise questions". 코퍼스: FinanceBench 10-K/10-Q + 투자자 덱 + 실적 발표 + 건축 도면 3장 = **1,914쪽**, 정답 있는 **77문항**, LLM 심판(정답 1 / 부분 0.5 / 오답 0). 위키 컴파일: 1,914쪽 → 위키 403쪽, **약 $1, gemini-3.1-flash-lite**. 점수: 라우팅+퓨전 검색+LLM 재순위(쪽별 비전 전사+이미지) **0.89** / 검색 없이 문서 전체를 컨텍스트에 **0.88** / 위키 + 위키가 가장 많이 인용한 원문 5쪽 **0.79** / 고전적 하이브리드 텍스트 청크 RAG **0.72** / 위키만 **0.64**. 위키-only는 77문항 중 30문항 감점, 그중 **25문항이 "위키에 정보 없음"**. 위키+원문은 최고 파이프라인에 10문항 지고 1문항 이김. **lint는 구현하지 않음.** 답변·심판 모델명 미기재, 외부 글/저장소 링크 없음. [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (구현자 의견) frankchu91 (2026-12-06, MindBase): hallaai의 0.64→0.79 상승이 자기 경험과 일치한다며 v0.4.5에서 검색을 **원문 레이어와 컴파일된 위키 레이어로 분리**. 근사 중복 탐지는 페이지 이름 슬러그 토큰 Jaccard ≥ 0.6 + 공유 토큰 2개 이상, 병합은 사람에게 맡김. [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

**B. 논문 (2026) — 모두 PDF 본문 대조**

- (측정, 사전등록) Cochran, "Single-Round Vector RAG vs an LLM-Compiled Wiki: A Preregistered Comparison on a Small Multi-Domain Research Corpus" (arXiv 2605.18490; v1 2026-05-18, v2 2026-08-16). **논문 24편, 13문항**, 두 시스템 모두 Claude Opus 4.7(xhigh)로 답변, 블라인드 심판 GPT-5.4(주) + Gemini 2.5 Pro. 위키는 도구를 쓰는 에이전트가 탐색. 사전등록 예측 3개: 교차 논문 종합 = 약하게 지지, RAG의 단일 사실 조회 = 지지(심판 민감), "위키는 구축이 비싸고 질의가 싸서 회수된다" = **기각**. [열람: PDF] — [arXiv 2605.18490](https://arxiv.org/abs/2605.18490)
- (측정) 같은 논문 비용표: 질의 13문항 합계 RAG **78,093** 토큰 vs 위키 **1,651,357** 토큰(약 21×; 양쪽 모두 prompt caching 끈 상태의 관측값). ingest는 RAG 1,401,996 토큰 vs 위키 **904,884,660** 토큰(등록 지표 기준 645배; 위키 입력의 96.2%가 cache read라서 과금 가중 환산 시 1.357억~1.615억, 97~115배). 저자: "no break-even point exists", 그리고 "The 21× per-query gap is a token ratio, not a dollar-cost ratio." [열람: PDF] — [arXiv 2605.18490](https://arxiv.org/abs/2605.18490)
- (측정) 같은 논문 3자 비교(사후 분석): 질의 토큰 single-RAG 78k / decomposition-RAG 491k / 위키 1,651k — decomp는 single의 6.3배, 위키보다 3.4배 저렴. 교차 논문 매핑 점수(주 심판) 3.50 / 9.00 / 9.75로 decomp가 위키와의 격차를 88% 닫음. 그러나 인용된 주장의 "supported" 비율은 single 18.9% / decomp 19.2% / **위키 40.2%** 로 위키 우위가 남음. 저자 결론: "Agentic traversal is the cost driver we measured, not compilation"; 사람 평가 없음이 가장 큰 한계; 캐시된 컨텍스트로 위키를 서빙하는 구성에는 일반화되지 않음. [열람: PDF] — [arXiv 2605.18490](https://arxiv.org/abs/2605.18490)
- (측정) Huerta(Zinnia Tech Solutions), "WiCER: Wiki-memory Compile, Evaluate, Refine" (arXiv 2605.07068, 2026-05-08). 여기서 "LLM Wiki"는 컴파일한 산출물을 KV 캐시로 통째로 서빙하는 구성. 리더 Llama 3.1 8B Instruct(Q5_K_M, 96K 창), 컴파일러·심판 Claude Sonnet. 선별 코퍼스(Policygenius 30기사, 약 67K 토큰, 창의 70%): full-context **4.38 vs RAG 4.08**(/5), TTFT 0.86초 vs 6.28초(7.3×). RepLiQA 17토픽(토픽당 80문서 55–95K 토큰, 창의 57–99%; 6,800문항): **FC 원문 3.46(1점 비율 17.3%) vs RAG 3.63(17.7%)** 로 역전 — FC가 1점인데 RAG는 4점 이상인 사례 557건. [열람: PDF] — [arXiv 2605.07068](https://arxiv.org/abs/2605.07068)
- (측정) 같은 논문의 blind 컴파일(평가 질문을 모르는 Claude Sonnet이 압축): 목표 75% → 실제 35.4%로 과압축, 품질 **2.32**(1점 비율 52.9%); 목표 50% → 12.2%, **2.25**(57.1%); 목표 25% → 8.2%, **2.14**(60.3%). 저자 설명: "Blind compilation loses facts because the compiler does not know which details downstream queries will target." WiCER 루프(문서당 진단 프로브 1개 → 1점 프로브에서 누락 사실 추출 → 보존 강제 재컴파일) 1~2회로 손실의 80% 회복(평균 3.24 vs 원문 FC 3.47, 15토픽), 치명적 실패 55% 상대 감소, 절제 실험에서 표적 진단 +0.95 vs 무작위 고정 +0.16. 반복 1회당 API 입력 약 130K·출력 약 17K 토큰, **약 $1–2, 약 50분**. 한계: Llama 3.1 8B 단일 모델, RAG는 고정 크기 청크·재순위 없음. [열람: PDF] — [arXiv 2605.07068](https://arxiv.org/abs/2605.07068)
- (독립 재현 — 부분적) WiCER 재현 저장소: 1개 토픽(`local_economy`)만 end-to-end 재현, 회복률 108%(논문 82%). **held-out 질문에서는 이득이 10%로 축소** — 같은 실행에서 두 질문 집합이 약 10배 차이. 논문이 프롬프트 1개만 공개했고 어떤 80문서를 샘플했는지 밝히지 않았다고 지적. [열람] — [notnbhd/WiCER_reproduce](https://github.com/notnbhd/WiCER_reproduce)
- (측정) Wright(UVA), "LLM-Compiled Wiki vs. Vector RAG for Classroom Question Answering" (arXiv 2612.02851, 2026-12-01). 코퍼스: DS3001 강의 + 교재 **81문서, 약 235k 토큰**(임베딩 토크나이저 기준). 위키: 주제당 개념 페이지 14개 + 메타 페이지 = 21쪽, index.md 765 토큰, 개념 페이지 중앙값 약 3,900 토큰. 답변 claude-opus-5(medium), 심판 gpt-5-mini, 100문항, 5조건. 전체 점수(/10): closed-book 8.65 / RAG top-k 9.71 / **원문 전체 9.89** / 위키 내비게이션 9.84 / 위키 전체 9.85. 최종 호출 입력 토큰: 131 / 18,847 / **338,671** / 13,937 / 96,031. [열람: PDF] — [arXiv 2612.02851](https://arxiv.org/abs/2612.02851)
- (측정) 같은 논문 질문 유형별(동일 토큰 예산 15,000): 단일 주제 RAG 9.93 vs 위키 내비 9.73(차 −0.20, 95% CI [−0.53, +0.02] — 0 포함; "the wiki's summaries sometimes omit a detail the raw files contain"). 교차 주제 RAG 9.49 vs **위키 내비 9.96**(+0.47, CI [0.24, 0.73]); 필요한 주장이 모두 컨텍스트에 들어온 비율 53% vs 87%. 예산을 절반(7,500)으로 줄이면 교차 주제 근거율 위키 93% vs RAG 73%. 위키 내비는 21쪽 중 약 3쪽(약 14%)만 읽고 위키 전체 조건과 동률(차 +0.01 [−0.09, +0.10]). 질문당 모델 호출 2.35회, 과금 토큰 20,186 vs RAG 18,847. "Ingest cost (compiling the wiki, embedding the chunks) was not measured." closed-book 답의 58%가 교재가 뒷받침하지 않는 주장 포함. [열람: PDF] — [arXiv 2612.02851](https://arxiv.org/abs/2612.02851)
- (측정) 같은 저자의 선행 논문 (arXiv 2609.25303, 2026-09-21): 59문항. 단일 사실 질문은 두 표현이 비슷("9.33 vs. 9.96", 어느 쪽이 어느 값인지 초록만으로는 불명확), 단원을 잇는 질문에서 위키 9.93·근거율 100% vs RAG 8.14·64%. [열람: PDF 초록] — [arXiv 2609.25303](https://arxiv.org/abs/2609.25303)

**C. 실무자 글·저장소**

- (자가보고 측정) "I Tested Karpathy's Second Brain Against the AI Setup I Already Use": 업무 파일 166개. 엄격 채점에서 기존 설정 10/20 vs 위키 5/20, 위키의 토큰 절감 **4.6%**, 위키 lint는 실제 65쪽인 위키를 87쪽이라고 보고. (검색요약 1회에서만 확인, 재검색으로 재확인 실패 — 낮은 신뢰도) [검색요약] — [unpromptable.substack.com](https://unpromptable.substack.com/p/karpathy-llm-wiki-tested)
- (자가보고 측정) Robert H. Eubanks, 로컬 하드웨어(Mac Mini M4 Pro 64GB): 컴파일된 위키로 26B 로컬 모델이 프런티어 에이전트 검색에 0.2점 차까지 접근(이전 3.8점), needle-in-haystack은 같은 정확도로 9배 빨라짐. 저자 본인이 일반 권고 전 스트레스 테스트가 필요하다고 단서. 후속편 제목 "72% Fewer Tokens, but Watch the Regressions". [검색요약] — [robertheubanks.substack.com](https://robertheubanks.substack.com/p/karpathys-wiki-pattern-tested-on)
- (실무 관찰) Samanta Fluture, "Stress-Testing the Karpathy Wiki" (2026-04-12): 어떤 도구도 못 잡은 깨진 백링크, LLM이 쓴 글과 본인이 검토한 글을 구분할 방법 없음, LLM이 LLM 출력을 검사하는 lint는 순환적. "비판 중 3개는 실재, 한 세션에 5개 수정 구현." 동시에 "Karpathy는 원문을 버리라고 한 적 없다"며 일부 비판은 허수아비라고 반박. [검색요약] — [samantafluture.com](https://samantafluture.com/blog/2026-04-12-stress-testing-the-karpathy-wiki)
- (실무 관찰) The Effortless Academic: 자기 논문으로 시험하니 방법은 잡았지만 신중한 프레이밍이 사라짐 — "The wiki lacked caution and overstated the source." [검색요약] — [effortlessacademic.com](https://effortlessacademic.com/andrej-karpathys-llm-wiki-doesnt-work-for-academics/)
- (실무 관찰, 수치 없음) Nipi64310/llmwiki-test: 소스 10개(504쪽 PDF 포함), Claude Opus 4.6 + Cursor, 위키 약 23쪽. **일괄 ingest는 문서를 훑기만 해 위키가 목차 수준**이 됨 → 한 번에 한 문서, 큰 파일은 구간별로 읽게 하니 정보 밀도 상승. pdfplumber는 표가 깨져 파서 교체. 평가 수치·토큰 비용 없음. [열람] — [Nipi64310/llmwiki-test](https://github.com/Nipi64310/llmwiki-test)
- (의견/제안, 자기 제품 홍보 성격) rohitg00 "LLM Wiki v2" gist: index.md는 "maybe 100-200 pages"까지, 이후 인덱스 자체가 한 번에 읽기엔 너무 김. 원 패턴은 모든 내용을 영원히 동등하게 유효하다고 취급. 제안: 신뢰도 점수, supersession, 망각 곡선식 감쇠, 하이브리드 검색(BM25+벡터+그래프, RRF), 자동 훅, 자가 치유 lint. **gist 본문에 측정 수치 없음.** [열람] — [rohitg00 gist](https://gist.github.com/rohitg00/2067ab416f7bbe447c1977edaaa681e2)
- (자가보고 측정, 프로젝트 저자) crow-hq/llm-wiki-v2: 11개 코퍼스(문서 2,019·질문 656)에서 분류기 라우팅이 LLM 토큰 63% 절감, 맞는 노트를 읽은 비율 99.5% vs LLM이 고를 때 79%, 1순위 정답 92% vs 73%. 성장 측정: Enron 메일 1,000통에서 **LLM-only 방식의 적중률이 "76% at the start falling to 60% at the end"**. README 스스로 "Our own measurements, one run per mode and corpus". [열람] — [crow-hq/llm-wiki-v2](https://github.com/crow-hq/llm-wiki-v2)
- (자가보고) 기타 gist 댓글: gowtham0992 — 23쪽 위키 lint가 16건 발견; ChavesLiu — ingest 1회가 "10–15 interconnected wiki pages"를 생성/수정; gimalay — 약 1,200쪽 개인 위키 운영(벤치마크 없음). [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (리뷰 의견) aicritique.org (2026-05-08): "No primary source in this review provides a controlled benchmark showing that LLM Wiki broadly outperforms RAG or GraphRAG across accuracy, cost, freshness, and governance." [검색요약] — [aicritique.org](https://www.aicritique.org/us/2026/05/08/andrej-karpathys-latest-concept-llm-wiki-and-the-future-of-enterprise-knowledge/)
- (의견) Hacker News 스레드(2차 보도 기준 274~296점, 댓글 약 89개): "그냥 RAG에 단계를 더한 것" vs "쓰기 루프와 lint가 차이"; 에이전트가 따라가지 못하는 시점이 온다는 것, 모든 페이지를 서로 비교하는 lint의 비용, 수개월간 확신에 찬 오답이 쌓이는데 lint가 못 잡을 수 있다는 경고. [검색요약] — [insights.marvin-42.com](https://insights.marvin-42.com/articles/hacker-news-picks-up-karpathys-llm-wiki-pattern-for-persistent-knowledge-bases)
- (의견) 오류 누적 비판: 질의가 AI 요약을 원문처럼 검색하고 이후 응답이 이전 LLM 응답 위에 추론하면서 원문까지의 chain of custody가 닳는다. [검색요약] — [foundanand.medium.com](https://foundanand.medium.com/the-hidden-flaw-in-karpathys-llm-wiki-e3a86a94b459)

### Inferences
- **(내 계산) woliveiras 수치의 재구성**: 78,268 / 266,000 = 29.4% → 댓글의 "29%"와 일치. 질문당 절감 266,000 − 78,268 = 187,732 토큰, 2,260,282 / 187,732 = **12.04** → "약 12문항"과 일치. 즉 손익분기는 "에이전트가 20편을 전부 읽는" 기준선 대비이고 lint 비용 제외 값이다(lint 103,097 포함 시 12.6문항). 캐시 읽기와 신규 입력을 구분하지 않은 총 토큰 기준이다.
- **(내 계산)** 같은 방식으로 Haiku: 123,723 / 275,150 = 45%, 손익분기 2,855,105 / 151,427 ≈ **19문항**. 싼 모델이 만든 위키는 토큰 기준 회수가 더 느렸다(달러 기준은 4절).
- 위키 질의 1회가 78k 토큰인 것은 위키 본문 크기가 아니라 에이전트 고정비(시스템 프롬프트·도구 왕복)가 지배한다는 뜻으로 보인다. Cochran의 "비용 동인은 컴파일이 아니라 에이전트 탐색"과 같은 방향이며, 6편에서 "절감 0"이 나온 이유로 타당하다(저자 원문 미열람이라 저자 설명과는 미대조).
- 세 독립 측정(hallaai, Wright, WiCER)이 같은 비대칭을 가리킨다: 위키의 약점은 환각보다 **누락**(컴파일이 버린 세부)이고 강점은 교차 문서 종합이다. WiCER에서는 컴파일러가 상위 모델(Claude Sonnet)이었는데도 목표의 절반 이하로 과압축했다 — 누락은 "싼 모델 탓"만이 아니라 컴파일러가 어떤 사실이 필요할지 모른다는 구조적 문제다.
- WiCER 재현의 "held-out 이득 10%"는 **평가 질문으로 위키를 다듬는 루프가 그 질문에 과적합**될 수 있음을 시사한다. evaluate-refine식 수정책을 채택한다면 프로브와 평가 질문셋을 분리해야 한다.
- 비교 대상 선택이 결론을 좌우한다: Cochran에서 위키 우위는 단일 라운드 RAG 대비였고 분해 검색을 붙이면 88%가 사라졌다. hallaai의 0.72는 "고전적 텍스트 청크 RAG"이고 본인 파이프라인(0.89)이 최고점이다.
- "LLM Wiki"라는 이름으로 서로 다른 세 구성이 평가되고 있다: (a) 에이전트가 도구로 탐색하는 위키(Karpathy 원형, Cochran, woliveiras), (b) index에서 몇 쪽만 골라 읽는 예산 제한 내비게이션(Wright), (c) 컴파일물을 통째로 캐시된 컨텍스트에 넣는 방식(WiCER). 비용 결론은 구성마다 정반대라서 수치를 옮길 때 구성을 함께 적어야 한다.

### Gaps
- woliveiras.com 원문은 열지 못함(호스트 차단). 6편 실험의 토큰 수치, 저자의 달러 비용 범위, 저자가 채택한 구체적 수정과 결론 문장은 미확인.
- hallaai의 답변/심판 모델, 질문 유형 분해, 재현 자료는 공개되지 않음.
- Substack 글 2편, mpt.solutions "Here's What Broke When I Ran It at Real Scale", Fluture·Effortless Academic 글은 제목/스니펫 수준. Reddit 스레드는 찾지 못함. HN 스레드 원문 미열람.
- **100소스를 넘는 규모에서 에이전트 탐색형 위키를 원문 RAG와 통제 비교한 측정은 찾지 못했다**(최대가 hallaai 1,914쪽/위키 403쪽 자가보고, crow-hq Enron 1,000통 자가보고).
- 검색요약에 나온 Cochran의 질문별 토큰 범위(5,019–7,721 / 29,623–213,460)는 PDF에서 찾지 못함. 논문 표현은 "RAG cluster (≤ 8k tokens) and Wiki cluster (∼30k–210k tokens)".

## 2. gist 이후 Karpathy의 후속 발언 (한계·개선)

### Takeaway
확인된 후속은 Farzapedia를 좋은 예로 소개한 X 게시물(2026-04-03 또는 04, 날짜 상충)과 "idea file" 프레이밍뿐이며, 한계나 개선을 다룬 후속 글·v2는 찾지 못했다. gist 댓글란에도 Karpathy의 답글은 없다.

### Cited Findings
- (1차, 일부만 확인) Karpathy의 X 게시물 제목 스니펫: "Farzapedia, personal wikipedia of Farza, good example following my Wiki LLM tweet. I really like this approach to personalization in a number of ways, compared to "status quo" of an AI that allegedly gets better the more you use it or something: 1. Explicit. The memory arti…" (이후 잘림). [검색요약 — 게시물 본문 미열람] — [x.com/karpathy/status/2040572272944324650](https://x.com/karpathy/status/2040572272944324650)
- (2차) 같은 게시물 보도: 메모리 산출물이 "explicit and navigable (the wiki), you can see exactly what the AI does and does not know", 그 밖에 데이터 소유·범용 파일 포맷 이식성을 장점으로 꼽음. Farzapedia는 일기·Apple Notes·iMessage 2,500개 항목으로 구축. 게시일은 출처에 따라 4월 3일 / 4월 4일로 상충. [검색요약] — [blockchain.news](https://blockchain.news/ainews/personal-ai-knowledge-bases-karpathy-highlights-farzapedia-s-file-first-personalization-approach-analysis)
- (2차) 원 X 스레드는 2026-04-02("using LLMs to build personal knowledge bases for various topics of research interest"), gist `llm-wiki.md`는 에이전트에 붙여 넣는 "idea file". Farzapedia 게시물을 패턴의 예시로 소개. [열람] — [akitaonrails/ai-memory 연구 문서](https://github.com/akitaonrails/ai-memory/blob/main/docs/research-karpathy-llm-wiki.md)
- (2차) "idea file" 개념(아이디어만 공유하면 상대의 에이전트가 구현을 맞춤화)을 이틀 뒤 후속으로 설명했다는 분석. [검색요약] — [lobsterpack.com](https://www.lobsterpack.com/blog/karpathy-llm-wiki-idea-files/)
- (확인) gist 댓글 중 Karpathy의 답글 없음; 그에게 직접 향한 댓글은 폴란드어 번역 게시 허락 요청뿐. [열람] — [Karpathy gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (논문의 해석) Cochran은 Karpathy의 직관 셋을 검정 대상으로 삼아 (i) 사전 컴파일이 종합을 돕는다 = 지지(단 분해 검색으로 상당 부분 완화), (ii) 원문 충실도를 희생할 수 있다 = 루브릭상 지지·주장 단위 검증에서는 반전, (iii) 비용이 질의에서 ingest로 이동해 유한 N에서 회수된다 = 기각으로 정리. [열람: PDF] — [arXiv 2605.18490](https://arxiv.org/abs/2605.18490)

### Inferences
- 패턴의 한계(누락, 규모, lint의 순환성) 보완은 원저자가 아니라 커뮤니티(댓글·포크·논문)에서 나오고 있다. "Karpathy가 권한 방식"이라는 표현은 gist 원문 범위(≈100소스, 필요 시 검색, 주기적 lint)까지만 정확하다.

### Gaps
- X 게시물 본문을 직접 열지 못해 전체 인용 불가. 한계/개선을 다룬 다른 Karpathy 게시물·인터뷰가 있는지 확인하지 못함.
- 2차 보도들은 Karpathy 본인 위키가 "~100 articles, ~400,000 words"였다고 전하지만 어느 URL의 주장인지 특정하지 못했고 원 트윗도 미열람 — 미검증. (WiCER 논문은 Karpathy 패턴의 컴파일 산출물을 "∼100K tokens for ∼100 articles"로 기술하고, 이를 "한 번 적재해 캐시하는" 구성으로 읽는다 — gist 원문의 index 탐색형 설명과는 다른 해석이며 수치도 2차 보도와 다르다.)
- 한 2차 기사(2026-11)가 "공식 v2는 없다", "Karpathy가 2026년 5월 Anthropic 사전학습 팀에 합류"라고 썼다는 검색요약이 있었으나 단일 출처·URL 불특정 — 미검증, 보고서에 사용하지 말 것.

## 3. Long context vs RAG vs 컴파일된 메모리: 연구가 말하는 것

### Takeaway
강한 모델에서 코퍼스가 컨텍스트에 들어가면 "전부 넣기"가 정확도로는 최고이거나 동률이다(Wright: 원문 전체 9.89가 최고점; Self-Route: LC가 RAG보다 7.6~13.1% 우위). 그 대가가 토큰이다(18~26배). 모델이 약하거나(8B는 80문서·55–95K 토큰에서 이미 RAG에 짐) 입력이 128k에 이르면 검색이 이긴다. 컴파일은 손실 압축이라 정밀 질문에서는 둘 모두에 질 수 있다.

### Cited Findings
- (측정) Li et al., "Retrieval Augmented Generation or Long-Context LLMs?" (EMNLP 2024 Industry; arXiv 2407.16833 v2): LC가 세 모델 모두에서 RAG를 앞섬 — 평균 **Gemini-1.5-Pro 7.6%, GPT-4o 13.1%, GPT-3.5-Turbo 3.6%**(Gemini·Contriever 평균 49.70 vs 37.33). 그러나 **63% 질의에서 두 방식의 예측이 완전히 동일**. Self-Route(검색 결과로 답할 수 있는지 모델이 자가판단, 불가 시 LC)는 비용을 Gemini-1.5-Pro 65%, GPT-4o 39% 절감 — GPT-4o는 토큰 61%로 46.83(LC 47.04), Gemini는 토큰 38.6%. [열람: PDF] — [arXiv 2407.16833](https://arxiv.org/abs/2407.16833)
- (측정) Databricks, "Long Context RAG Performance of LLMs" (Leng et al., arXiv 2411.03538, 2024-11-05): 20개 모델, 컨텍스트 2,000~128,000 토큰(가능하면 200만). o1, GPT-4o(mini), Claude 3.5 Sonnet, Claude 3 Opus, Gemini는 100k까지 정확도가 꾸준히 향상. Llama 3.1 405B는 32k 이후, GPT-4-0125-preview는 64k 이후 하락; "most LLMs only showed increasing RAG performance up to 16-32k tokens." 검색 recall 포화: NQ 8k, DocsQA 96k, **FinanceBench 128k**. [열람: PDF] — [arXiv 2411.03538](https://arxiv.org/abs/2411.03538)
- (측정) LaRA (arXiv 2502.09977 v2, 2025): 32k에서는 LC가 평균 2.4% 우위, **128k에서는 RAG가 3.68% 우위로 역전**. 모델 의존: 128k에서 RAG가 Llama-3.2-3B에 +6.48%, Mistral-Nemo-12B에 +38.12%; "For models with strong long-text capabilities, such as GPT-4o and Claude-3.5-sonnet, LC generally outperforms RAG." [열람: PDF] — [arXiv 2502.09977](https://arxiv.org/abs/2502.09977)
- (측정) Li et al., "Long Context vs. RAG for LLMs: An Evaluation and Revisits" (arXiv 2501.01880, 2024-12-27): 12개 데이터셋, 외부 컨텍스트 없이 풀리는 문항 제거. "LC generally outperforms RAG in question-answering benchmarks, especially for Wikipedia-based questions. **Summarization-based retrieval performs comparably to LC, while chunk-based retrieval lags behind.** However, RAG has advantages in dialogue-based and general question queries." 선행 연구는 데이터셋당 약 200문항 소표본이라 불일치가 컸다고 지적. [열람: PDF] — [arXiv 2501.01880](https://arxiv.org/abs/2501.01880)
- (측정) "The Token Tax of Epistemic Accuracy" (arXiv 2606.20898, 2026-06-18): 제조 안전 문서, gpt-5.4-mini·gpt-5.4-nano, 324개 매칭 쌍. Long-context **73.1% vs semantic RAG 65.4%**, 질의당 토큰 비용 **26배**. [열람: PDF] — [arXiv 2606.20898](https://arxiv.org/abs/2606.20898)
- (측정) Chan et al., "Don't Do RAG: When Cache-Augmented Generation is All You Need" (arXiv 2412.15605 v2): Llama 3.1 8B, 지식 세트 **21k / 32k / 85k 토큰**(HotPotQA 16~64문서 등)을 KV 캐시로 선적재. 생성 시간 0.8512초(CAG) vs 9.3197초(캐시 없는 in-context). 장문 컨텍스트에서 성능 저하 가능성과 컨텍스트 길이 제약을 저자가 명시. [열람: PDF] — [arXiv 2412.15605](https://arxiv.org/abs/2412.15605)
- (비판/의견) CAG 리뷰: 공정한 기준선은 같은 축소 문서 집합 위의 RAG이거나 선별되지 않은 더 큰 컨텍스트의 CAG여야 한다. [검색요약] — [liner.com 리뷰](https://liner.com/review/dont-do-rag-when-cacheaugmented-generation-is-all-you-need)
- (측정) WiCER의 교차점: 30문서·67K 토큰(창의 70%)에서는 FC 4.38 > RAG 4.08, 80문서·55–95K 토큰(창의 57–99%)에서는 FC 3.46 < RAG 3.63 — 8B 리더 기준. 저자는 원인을 "lost in the middle"/attention dilution으로 설명. [열람: PDF] — [arXiv 2605.07068](https://arxiv.org/abs/2605.07068)
- (측정) Wright: 약 235k 토큰 코퍼스 전체(답변 모델 기준 입력 338,671 토큰)를 claude-opus-5에 넣은 조건이 9.89로 최고, 위키 전체(96,031 토큰) 9.85, 위키 내비 9.84, RAG top-k 9.71. "With everything in context, the two representations were indistinguishable." [열람: PDF] — [arXiv 2612.02851](https://arxiv.org/abs/2612.02851)
- (자가보고 측정) hallaai: 문서 전체 0.88 ≈ 최고 RAG 0.89 > 위키+원문 5쪽 0.79 > 텍스트 청크 RAG 0.72 > 위키만 0.64. [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (측정, 2차 보도만) Chroma "Context Rot" (2025-07, Hong·Troynikov·Huber): 18개 모델 전부가 입력이 길어질수록 성능 하락(창 한계 훨씬 전부터). needle-질문 유사도가 낮을수록 하락이 빠르고, distractor가 해롭고(Claude는 기권, GPT는 환각 경향), 섞인 haystack이 일관된 것보다 나았음. LongMemEval에서 약 300토큰 집중 프롬프트 vs 약 113,000토큰 전체 이력 비교. [검색요약 — 1차 보고서(research.trychroma.com/context-rot) 미열람] — [hivetrail.com](https://hivetrail.com/blog/context-rot-chroma-study), [beri.net](https://www.beri.net/learning/chroma-context-rot-report)
- (벤더 지침) Anthropic "Contextual Retrieval" (2024-09-19): 지식 베이스가 **200,000 토큰(약 500쪽) 미만이면 전체를 프롬프트에 넣고 RAG를 생략**할 수 있고 prompt caching이 지연을 2배 이상·비용을 최대 90% 줄인다. 그 이상에서는 contextual embeddings + contextual BM25 + rerank로 top-20 검색 실패율 5.7% → 1.9%(67% 감소; 단계별 35%/49%/67%). [열람] — [anthropic.com/news/contextual-retrieval](https://www.anthropic.com/news/contextual-retrieval)
- (측정) "Route Before Retrieve" (arXiv 2605.10235, 2026-05): 문서 처리 전에 RAG/LC를 고르는 Pre-Route의 계획 비용은 100k 토큰 LC 1회의 4% 미만. [열람: PDF — 해당 문장만 확인] — [arXiv 2605.10235](https://arxiv.org/abs/2605.10235)
- (측정, 세부 미확인) ChatQA 2 (arXiv 2407.14482): 32K까지는 top-k 청크가 충분하면 RAG가 LC를 근소하게 앞설 수 있음. SagaScale (arXiv 2601.09723): 책 길이 벤치마크에서 창 한계 때문에 LC 우위 없음. [검색요약] — [arXiv 2407.14482](https://arxiv.org/pdf/2407.14482), [arXiv 2601.09723](https://arxiv.org/pdf/2601.09723)

### Inferences
- 문헌이 일관되게 말하는 것은 **교차점의 존재**이고, 교차점은 모델 강도에 따라 이동한다: Llama 8B는 55–95K 토큰에서 이미 RAG에 지고, 2024년 프런티어는 32k에서 LC 우위·128k에서 평균적으로 역전(강한 모델은 여전히 LC 우위), 2026년 Opus 5는 34만 토큰 원문 전체 투입이 최고점이었다(Wright, 단일 코퍼스).
- 2501.01880의 "요약 기반 검색은 LC와 비슷하고 청크 기반 검색이 뒤처진다"는 위키형 표현에 유리한 간접 근거다. 다만 계층 요약 검색(RAPTOR류)을 평가한 것이지 LLM Wiki를 직접 평가한 것은 아니다.
- 컴파일된 위키는 이 축에서 **손실 압축**이다. 압축이 버린 사실은 읽기 전략으로 복구되지 않으므로 정밀 질문 비중이 높으면 원문 경로를 남겨야 한다.
- Self-Route의 "63% 질의에서 예측 동일"은 위키/원문 이중 구조에도 적용 가능한 설계 근거다: 싼 경로(위키 내비)로 먼저 답하고, 답할 수 없다고 판단되는 질문만 원문으로 보낸다. 위키에 대해 이를 직접 측정한 연구는 없다(추정).

### Gaps
- Chroma 1차 보고서 미열람 — 2차 블로그의 실험 규모 수치(8개 길이·11개 위치·194,480 호출)는 한 블로그에서만 나와 본문에서 제외.
- LaRA에 대해 검색요약이 전한 "128k에서 GPT-4o·Claude-3.5-Sonnet LC가 9.09%·8.98% 우위"는 PDF에서 해당 수치를 찾지 못해 제외(정성적 문장만 확인).
- 2026년 프런티어 모델에서 20만~100만 토큰 구간의 full-context 정확도 하락을 다수 코퍼스로 정량화한 독립 연구는 찾지 못함(Wright 1건, 단일 강의 코퍼스·LLM 심판).
- "The Bottleneck Is Retrieval, Not Reading" (arXiv 2610.26951)은 제목만 확인, 내용 미확인.

## 4. 경제성: ingest 비용 vs 질의당 절감, 손익분기, 캐싱·배치, 싼 모델의 품질 대가

### Takeaway
손익분기는 기준선과 구성에 따라 정반대다: "에이전트가 원문 전부를 읽는" 기준선 대비로는 20편에서 약 12문항에 회수(6편에서는 회수 불가)되지만, 벡터 RAG 기준선 대비로는 에이전트 탐색형 위키의 질의가 약 21배 토큰을 쓰고 ingest도 97~645배라 손익분기가 없다. prompt caching(읽기 0.05~0.1×)은 "원문 전부 넣기"의 질의당 비용을 위키 내비게이션과 같은 자릿수로 낮추므로, 컨텍스트에 들어가는 규모에서 위키의 근거는 비용이 아니라 교차 문서 종합 품질이어야 한다.

### Cited Findings
- (자가보고 측정) ingest 고정비: 글 1편당 평균 약 113k 토큰·201초·도구호출 16.6회(Opus 5.5, 20편 합계 2,260,282 토큰). Haiku 5.5는 합계 2,855,105 토큰·도구호출 648회. lint 1회: Opus 103,097 토큰, Haiku 161,725 토큰. [열람] — [pilot20-opus-metrics.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/pilot20-opus-metrics.md), [pilot20-haiku-metrics.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/pilot20-haiku-metrics.md)
- (자가보고 측정) 손익분기: 20편에서 "about 12 questions"(Opus), 6편에서는 절감 없음. [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (측정) 반대 결과(Cochran, 24논문): ingest 위키 904,884,660 토큰(96.2%가 cache read; 과금 가중 1.357억~1.615억) vs RAG 1,401,996; 질의 13문항 합계 위키 1,651,357 vs RAG 78,093(캐싱 끈 관측값). 사전등록 손익분기 공식의 분모가 음수(−121,020 토큰/질문)라 "no positive-query crossover". [열람: PDF] — [arXiv 2605.18490](https://arxiv.org/abs/2605.18490)
- (측정) 예산 제한 내비게이션(Wright): 위키 내비 과금 토큰 20,186/질문(호출 2.35회) vs RAG top-k 18,847(1회) — RAG가 약 7% 적음, 지연은 25초 vs 28초로 비슷. full-context 조건은 prompt caching에 의존하며 "Without it, A-full would send about 18 times as many tokens per question as A-ret." ingest 비용은 미측정. [열람: PDF] — [arXiv 2612.02851](https://arxiv.org/abs/2612.02851)
- (측정) 누락 복구 루프의 비용(WiCER): 80문서 토픽 1개에 대해 반복 1회 약 130K 입력 + 17K 출력 토큰, Sonnet 가격으로 약 $1–2, 약 50분, "cost scales linearly with corpus size". [열람: PDF] — [arXiv 2605.07068](https://arxiv.org/abs/2605.07068)
- (자가보고 측정) 초저가 모델 컴파일: 1,914쪽 → 위키 403쪽을 gemini-3.1-flash-lite로 **약 $1**. 그 위키만으로는 0.64, 77문항 중 25문항이 "위키에 없음". [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (자가보고 측정) 싼 모델의 탐지 품질: 교차 글 문제 Opus 8/9 vs Haiku 4/9, 참조 형식 33/41 vs 22/41; 단일 문서 오류는 동률(9/13), 추론 공백은 Haiku 21/36 vs Opus 18/36. [열람] — [results/verification.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/results/verification.md)
- (자가보고 측정) lint 자체의 오류 사례: 실제 65쪽 위키를 87쪽으로 보고. [검색요약 — 낮은 신뢰도] — [unpromptable.substack.com](https://unpromptable.substack.com/p/karpathy-llm-wiki-tested)
- (자가보고 측정) 분류기 라우팅으로 filing의 LLM 토큰 63% 절감, 정가 기준 비용비 0.59×(가장 싼 제공자 기준으로는 1.02×로 이득 소멸). [열람] — [crow-hq/llm-wiki-v2](https://github.com/crow-hq/llm-wiki-v2)
- (공식 가격, 2026-12-18 열람) Anthropic prompt caching 배수: 5분 캐시 쓰기 1.25×, 1시간 캐시 쓰기 2×, 캐시 읽기 대부분 모델 0.1× — **Opus 5.5·Sonnet 5.5는 0.05×**, Fable 5.2/5.1은 0.025×. 5분 캐시는 읽기 1회, 1시간 캐시는 읽기 2회 후부터 이득. **Batch API는 입력·출력 50% 할인**, "Batch API and prompt caching discounts can be combined". [열람] — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- (공식 가격) 입력/출력 $/MTok: Opus 5.5 $4/$20(캐시 읽기 $0.20), Opus 5 $5/$25(캐시 읽기 $0.50), Sonnet 5.5 $2/$10(캐시 읽기 $0.10), Haiku 5.5 $0.10/$0.50(프롬프트 ≤100k 토큰)·$0.50/$2.50(>100k), Fable 5.2 $8/$40. Claude 4.6 이후 모델(Haiku 5.5 제외)은 1M 컨텍스트를 표준가로 제공. [열람] — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- (공식) Claude Managed Agents 세션에는 Batch 할인이 적용되지 않음(상태형·대화형이라 배치 모드 없음). [열람] — [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing)
- (벤더 지침) prompt caching은 지연 2배 이상·비용 최대 90% 절감; RAG용 청크 문맥화는 문서 100만 토큰당 $1.02 1회(800토큰 청크 가정). [열람] — [anthropic.com/news/contextual-retrieval](https://www.anthropic.com/news/contextual-retrieval)
- (측정) LC는 RAG 대비 질의당 토큰 26배(Token Tax); Self-Route는 LC 대비 39~65% 절감하며 성능 유지. [열람: PDF] — [arXiv 2606.20898](https://arxiv.org/abs/2606.20898), [arXiv 2407.16833](https://arxiv.org/abs/2407.16833)

### Inferences
- **(내 계산) ingest 비용은 패턴보다 하네스가 결정한다**: 소스 1건당 등록 토큰이 woliveiras 약 0.113M(블로그 글, 서브에이전트 1회) vs Cochran 약 37.7M(논문, 904.9M/24; 과금 가중 5.7~6.7M) — 두 자릿수 이상 차이. 소스 길이·하네스가 달라 직접 비교는 아니지만, "위키 ingest 비용"을 단일 수치로 말할 수 없다는 점은 분명하다.
- **(내 계산) woliveiras ingest 달러 범위**(토큰 합계 × 정가, 입출력 미분리라 상·하한만): Opus 5.5 2.26M 토큰 = $9.0(전부 입력)~$45.2(전부 출력). Haiku 5.5 2.86M 토큰 = $0.29~$1.43(≤100k 요금) 또는 $1.43~$7.14(>100k 요금). 같은 입출력 비율이면 Haiku ingest는 Opus보다 약 6~32배 싸다(토큰은 26% 더 씀). 합계에 캐시 읽기가 섞여 있을 가능성이 높아 실제 청구액은 하한 쪽일 것(추정).
- **(내 계산) Wright의 조건별 질의당 입력 비용**(입력 토큰만, 출력 제외): 원문 전체 338,671 토큰 — Opus 5 비캐시 $1.69 / 캐시 읽기 $0.17, Opus 5.5 비캐시 $1.35 / 캐시 읽기 $0.068, Sonnet 5.5 $0.68 / $0.034. 위키 전체 96,031 토큰 — Opus 5.5 비캐시 $0.38 / 캐시 읽기 $0.019. 위키 내비 20,186 토큰 — Opus 5.5 $0.081. RAG top-k 18,847 토큰 — Opus 5.5 $0.075. 즉 **캐시가 살아 있는 동안은 최고점 조건(원문 전체)이 위키 내비·RAG와 같은 자릿수 비용**이다. 질문이 캐시 TTL(5분/1시간)보다 드물게 오면 매번 캐시 쓰기(1.25~2×)를 다시 내므로 내비/RAG가 20배 가까이 싸다.
- **(추정) 증분 ingest는 캐시와 충돌할 수 있다**: 위키 페이지나 index.md를 프롬프트 접두부에 넣는 구성이면 ingest가 페이지 10~15개를 고칠 때마다 접두부 캐시가 무효화된다. 안정적인 부분(스키마, 원문)과 자주 바뀌는 부분(index, 최근 로그)을 분리 배치해야 캐시 이득이 유지된다. 이를 측정한 출처는 찾지 못했다.
- **lint 배치는 Batch API와 맞는다**(비대화형, 50% 할인, 공통 접두부 캐시와 중첩) — 가격 문서에 근거한 추론. 단 에이전트 루프형 lint(도구 왕복, Managed Agents)는 배치 할인 대상이 아니므로 "페이지 묶음별 단발 판정 요청"으로 구조화해야 한다.
- **싼 모델의 대가는 과제별로 다르다**: 단일 문서 내 오류 탐지는 Haiku≈Opus였지만 교차 문서 문제 탐지는 절반(4/9 vs 8/9, 단일 실행). lint의 핵심 가치가 교차 문서 모순·낡은 주장 탐지라면 lint에 싼 모델을 쓰는 것은 가장 필요한 부분의 recall을 깎는다. 반대로 누락은 상위 모델 컴파일러(WiCER의 Claude Sonnet)에서도 발생했으므로 모델 등급을 올리는 것만으로는 해결되지 않는다.
- 측정치와 가장 잘 맞는 구성(추론): ingest는 중급 모델로 문서 단위 증분, 교차 문서 lint는 상위 모델 + Batch, 질의는 예산 제한 내비게이션(Wright 방식: index + 2~3쪽)으로 두고 에이전트 자유 탐색(Cochran에서 21×)은 피한다.

### Gaps
- 입력/출력/캐시 읽기를 분리한 ingest·질의 달러 비용을 보고한 출처 없음(woliveiras는 합계만, Cochran은 토큰 비율이며 "달러 비율이 아님"을 명시, Wright는 ingest 미측정).
- prompt caching을 켠 상태에서 위키 vs full-context vs RAG의 달러 손익분기를 직접 측정한 연구 없음(위 달러 수치는 전부 내 계산).
- Batch API로 lint를 돌렸을 때의 품질·비용 실측 없음. lint 비용이 페이지 수에 따라 어떻게 증가하는지(쌍별 비교 시 O(n²) 우려는 HN 의견 수준) 실측 없음.
- 모델만 바꿔 ingest 품질(누락률)을 통제 비교한 실험은 woliveiras 1건(조건당 1회 실행)뿐.

## 5. 단계적 도입 지침: 언제 원문 직투입 → index.md → 검색 도구 → 위키+원문 하이브리드로 가고, 언제 위키를 만들지 말아야 하나

### Takeaway
측정 근거를 이으면: 코퍼스가 한 컨텍스트(강한 모델 기준 대략 20만~30만 토큰, 수십 문서)에 들어가고 질문이 사실 조회 위주면 위키 없이 원문을 캐시해 넣는 것이 정확도 최고이자 가장 단순하다. 위키는 수십~약 100소스에서 반복 질의와 교차 종합 수요가 있을 때 index.md만으로 시작하고, 수백 페이지를 넘으면 검색(qmd류)을 붙이며, 정밀 질문이 중요하면 규모와 무관하게 처음부터 원문 경로를 병행한다. 단계 경계의 수치는 대부분 의견·자가보고이고 통제 측정된 임계값은 없다.

### Cited Findings

**0단계 — 위키 없이 원문을 컨텍스트에**
- (벤더 지침) 200,000 토큰(약 500쪽) 미만 지식 베이스는 전체를 프롬프트에 + prompt caching. [열람] — [anthropic.com/news/contextual-retrieval](https://www.anthropic.com/news/contextual-retrieval)
- (측정) 81문서·약 235k 토큰 코퍼스에서 원문 전체 투입이 전 조건 최고(9.89), 근거율 100%. [열람: PDF] — [arXiv 2612.02851](https://arxiv.org/abs/2612.02851)
- (자가보고 측정) 6편에서는 위키가 컨텍스트를 전혀 절약하지 못함; 1,914쪽 코퍼스의 문서 단위 질문에서 문서 전체 0.88 vs 위키만 0.64. [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (논문 권고, 8B 로컬 모델 기준) "full-context Q8 KV cache for ≲50 documents; RAG when they exceed context; and WiCER-compiled topic shards for larger corpora". [열람: PDF] — [arXiv 2605.07068](https://arxiv.org/abs/2605.07068)
- (벤더 주장) Atlan: LLM 위키의 실용 상한은 50,000~100,000 토큰 아래이고 컨텍스트 창 하나를 넘으면 토큰 절감 주장이 사라진다. [검색요약] — [atlan.com](https://atlan.com/know/llm-wiki-vs-rag-knowledge-base/)

**1단계 — 위키 + index.md**
- (원저자) index.md는 약 100소스·수백 페이지에서 "surprisingly well". [열람] — [Karpathy gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (자가보고 측정) 20편부터 토큰 절감(전부 읽기의 29%), 약 12문항에 ingest 회수. [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (측정) 81문서 코퍼스에서 index(765 토큰) + 개념 페이지 2~3쪽만 읽는 내비게이션이 위키 전체 투입과 동률이고 교차 주제 질문에서 RAG top-k를 앞섬(9.96 vs 9.49). 페이지를 예산에 맞춰 쪼개지 않고 주제당 1쪽(중앙값 3,900 토큰)으로 유지. [열람: PDF] — [arXiv 2612.02851](https://arxiv.org/abs/2612.02851)
- (실무 관찰) ingest는 한 번에 한 문서씩 — 일괄 ingest는 목차 수준의 얕은 위키를 만든다. [열람] — [Nipi64310/llmwiki-test](https://github.com/Nipi64310/llmwiki-test)

**2단계 — 검색 도구 추가**
- (의견) index.md는 "maybe 100-200 pages"까지; 같은 저자가 댓글에서는 "200-500 documents"를 인덱스 붕괴 지점으로 제시(둘 다 미측정). [열람] — [rohitg00 gist](https://gist.github.com/rohitg00/2067ab416f7bbe447c1977edaaa681e2)
- (자가보고 측정) LLM이 인덱스를 단계별로 걷는 방식은 Enron 메일 1,000통을 쌓는 동안 적중률 76% → 60%로 하락; 검색(BM25, 선택적 임베딩)만으로 맞는 노트를 99.2% 찾음. [열람] — [crow-hq/llm-wiki-v2](https://github.com/crow-hq/llm-wiki-v2)
- (도구 사실) qmd: 로컬 마크다운 검색 — BM25(SQLite FTS5) + 벡터 + `qmd query`(LLM 질의 확장 → 두 인덱스 검색 → RRF 융합 → LLM 재순위), 로컬 GGUF 모델 3종(임베딩 약 300MB, 재순위 약 640MB, 질의 확장 약 1.1GB), CLI·MCP 서버 제공. 코퍼스 크기 한계 명시 없음; 필터된 청크 벡터 20,000개 이하면 전수 스캔. README의 벤치마크(BM25 약 0.50 / 벡터 약 0.70 / 하이브리드 약 1.00)는 작은 예시 픽스처용. [열람] — [tobi/qmd](https://github.com/tobi/qmd)
- (의견) "규모가 커지면 위키 자체가 코퍼스가 되어 검색이 다시 필요해진다." [검색요약] — [dev.to/jgravelle](https://dev.to/jgravelle/a-radical-diet-for-karpathys-token-eating-llm-wiki-59ng)

**3단계 — 위키 + 원문 검색 하이브리드**
- (자가보고 측정) 위키 + 위키가 인용한 원문 5쪽 = 0.79(위키만 0.64, 텍스트 청크 RAG 0.72보다 높고 문서 전체 0.88보다 낮음). [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (구현 사례) MindBase v0.4.5가 검색을 원문 레이어와 위키 레이어로 분리. [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (측정) 단일 주제 질문은 RAG가 수치상 우위(9.93 vs 9.73, CI가 0 포함), 원인은 위키 요약의 세부 누락. [열람: PDF] — [arXiv 2612.02851](https://arxiv.org/abs/2612.02851)
- (논문 권고) "Single-round RAG for cost-sensitive point-source retrieval. Decomp-RAG for multi-paper synthesis where structure matters … Wiki for evidence-artifact claim-citation alignment, despite the ∼21× per-query token premium". [열람: PDF] — [arXiv 2605.18490](https://arxiv.org/abs/2605.18490)
- (측정) 질의별 라우팅 근거: LC와 RAG 예측이 63% 질의에서 동일하므로 쉬운 질의는 싼 경로로, 나머지만 비싼 경로로 보내 39~65% 절감. [열람: PDF] — [arXiv 2407.16833](https://arxiv.org/abs/2407.16833)
- (측정) 누락을 줄이는 컴파일 측 대안: 진단 프로브로 누락 사실을 찾아 재컴파일(손실의 80% 회복; 독립 재현에서는 held-out 이득 10%). [열람: PDF / 열람] — [arXiv 2605.07068](https://arxiv.org/abs/2605.07068), [notnbhd/WiCER_reproduce](https://github.com/notnbhd/WiCER_reproduce)
- (채택 사례) akitaonrails/ai-memory의 설계 결정: 마크다운+git을 진실 원천으로, 임베딩은 인덱스로만, 하이브리드 검색은 새로운 질의의 폴백, 명시적·예약된 통합, v2의 수명주기 기능(감쇠·supersession·신뢰도) 채택; "벡터 DB + 챗 래퍼"와 불투명 메모리는 기각. [열람] — [akitaonrails/ai-memory 연구 문서](https://github.com/akitaonrails/ai-memory/blob/main/docs/research-karpathy-llm-wiki.md)

**위키를 만들지 말아야 할 때 (근거가 있는 경우만)**
- (자가보고 측정) 소규모(6편) — 절감 0. 정밀 수치·재무형 질문 위주 — 위키만 0.64. [열람: gist 댓글] — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- (측정) 단일 사실 조회 위주이고 비용에 민감 — 단일 라운드 RAG가 적합, 에이전트 탐색형 위키는 질의당 21배 토큰. [열람: PDF] — [arXiv 2605.18490](https://arxiv.org/abs/2605.18490)
- (측정) 코퍼스가 컨텍스트에 들어가고 캐시를 쓸 수 있음 — 원문 전체가 위키 전체와 구별되지 않거나 앞섬. [열람: PDF] — [arXiv 2612.02851](https://arxiv.org/abs/2612.02851)
- (실무 관찰) 신중한 단서가 중요한 학술 자료 — 위키가 원문을 과장. [검색요약] — [effortlessacademic.com](https://effortlessacademic.com/andrej-karpathys-llm-wiki-doesnt-work-for-academics/)
- (자가보고 측정) 업무 파일 166개에서 기존 설정 10/20 vs 위키 5/20, 토큰 절감 4.6%. [검색요약 — 낮은 신뢰도] — [unpromptable.substack.com](https://unpromptable.substack.com/p/karpathy-llm-wiki-tested)

### Inferences
- **제안하는 단계표(종합 추론; 경계값마다 근거 강도가 다름)**

| 단계 | 대략적 규모·조건 | 구성 | 경계의 근거 |
|---|---|---|---|
| 0 | 수십 문서 이하, 약 20만~30만 토큰 이하, 질문이 조회 위주이거나 횟수가 적음 | 원문 그대로 컨텍스트 + prompt caching. 위키 없음 | Wright 235k 토큰에서 원문 전체 최고점(논문), Anthropic 200k 지침(벤더), woliveiras 6편(자가보고), WiCER ≲50문서(논문, 8B 모델) |
| 1 | 약 20~100 소스, 반복 질의(10여 회 이상)와 교차 종합 수요 | 위키 + index.md + log.md, 문서 단위 증분 ingest, 질의는 index + 2~3쪽 내비게이션 | gist(원저자 경험), woliveiras 20편·12문항(자가보고), Wright 81문서(논문) |
| 2 | 위키 100~수백 페이지 초과 | BM25/벡터 하이브리드 검색(qmd 등)을 index 앞단에 | rohitg00 100–200쪽(의견), crow-hq 76→60%(자가보고) — **통제 측정 없음** |
| 3 | 규모 무관, 정밀 사실·수치 질문이 중요할 때 | 위키(종합·탐색) + 원문 검색/인용 원문 동시 투입, 질의 라우팅 | hallaai 0.64→0.79(자가보고), Wright 단일 주제 열세(논문), Cochran 권고(논문), Self-Route(논문) |

- 3단계는 "규모가 커진 뒤"가 아니라 **질문 유형**으로 결정해야 한다: 측정된 위키의 실패는 규모가 아니라 누락에서 왔고, 14쪽짜리 위키(Wright)에서도 단일 주제 질문의 세부 누락이 관찰됐다.
- 위키의 비용 논리가 성립하는 구간은 좁다: 하한은 캐시된 full-context, 상한은 검색이 필요해지는 지점이다. 그 사이에서 위키를 정당화하는 것은 토큰 절감보다 (a) 교차 문서 종합의 사전 계산(Wright·Cochran 모두 지지), (b) 주장-인용 정합성(Cochran 40.2% vs 18.9%), (c) 사람이 읽고 고칠 수 있는 명시적 산출물이라는 점(Karpathy의 Farzapedia 논거)이다.
- "대용량 메모리를 증분 기록 + LLM lint 배치로 관리"라는 처방은 gist 원문과 일치하지만, 측정 근거로 보면 **lint 단독으로는 부족**하다: (1) lint는 위키 안의 모순·낡은 주장을 찾는 절차라 컴파일이 버린 사실(측정된 최대 실패 원인)을 볼 수 없고, (2) 싼 모델은 교차 문서 문제의 절반을 놓쳤으며, (3) lint가 틀린 사실을 보고한 사례와 LLM이 LLM을 검사하는 순환성 지적이 있고, (4) hallaai는 lint 없이 측정했으므로 lint가 0.64를 얼마나 올리는지는 아무도 재지 않았다. 측정으로 뒷받침되는 보완책은 원문 경로 병행(+0.15)과 원문 기반 프로브로 누락을 진단하는 루프(손실의 80% 회복, held-out 검증 필요)다.

### Gaps
- 1→2단계 경계(index.md가 깨지는 페이지 수)는 의견(100–200쪽, 200–500문서)과 자가보고 1건뿐, 통제 실험 없음.
- qmd를 LLM 위키에 붙였을 때의 정확도·토큰 효과를 측정한 글은 찾지 못함.
- 수천 페이지 이상 위키의 장기(수개월) 운영에서 오류 누적률·lint 탐지율을 추적한 종단 데이터 없음.
- 주기적 lint가 답변 정확도를 얼마나 개선하는지(lint 전후 비교) 측정한 출처 없음.
- 한국어 코퍼스·질의 평가는 찾지 못함(Nipi64310의 중국어 사례가 유일한 비영어 실무 기록이며 수치 없음).
- 이 세션 네트워크에서 열지 못한 호스트(woliveiras.com, substack, x.com, medium, news.ycombinator.com, research.trychroma.com 등)를 허용하면 [검색요약] 항목을 원문으로 승격할 수 있다.
