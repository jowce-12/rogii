# LLM 위키(증분 갱신형 영속 메모리)의 오류 전파·누적과 쓰기 경로(write-path) 안전장치

조사일 2026-12-18. **표기 규칙** — 근거 등급: `[측정]` 실험·실측 결과, `[제안]` 설계 제안(효과 미측정 또는 저자 자체 소규모 검증), `[의견]` 논평, `[벤더]` 공급사 자체 보고 수치. 접근 등급: `(열람)` 페이지를 직접 가져와 읽음, `(발췌)` 검색 도구가 돌려준 해당 페이지 발췌·요약만 확인하고 **원문 전체는 열지 못함**. 이 세션의 네트워크가 arxiv.org 등 대부분의 호스트를 차단해(github.com 계열만 열람 가능) 논문은 대부분 `(발췌)` 등급이다. arXiv 클라우드 미러에서 PDF를 내려받아 핵심 수치를 대조하려던 시도는 세션의 권한 시스템이 거부해 수행하지 못했다. 따라서 `(발췌)` 수치는 최종 보고서에 쓰기 전에 원문 표와 대조할 것을 권한다. 2차 요약을 거쳐 얻은 수치는 그 사실을 따로 적었다.

## 1. 반복적인 LLM 메모리 갱신에서 오류가 누적·증폭된다는 실증 근거와 그 크기

### Takeaway
오류 누적은 추측이 아니라 여러 독립 연구에서 측정된 현상이다. 무선별 추가(add-all)는 메모리를 아예 고정해 두는 것보다 나빴고, 누적 컨텍스트를 LLM이 통째로 다시 쓰면 한 번의 갱신으로 18,282토큰이 122토큰으로 붕괴한 사례가 보고됐다. 다만 Karpathy식 위키 자체를 대상으로 한 통제 실험은 1인 실험 1건(조건당 1회 실행)뿐이어서, 위키에서의 "증폭 배율"은 아직 숫자로 확정되지 않았다.

### Cited Findings

**(a) 에이전트 메모리에서의 오류 전파 — Xiong et al., "How Memory Management Impacts LLM Agents" (arXiv 2025-05, ACL 2026 long paper pp. 623–645)**
- `[측정](발췌)` "experience-following" 성질: 현재 과제 입력과 검색된 메모리 레코드의 입력이 비슷할수록 에이전트 출력도 그 레코드의 출력과 비슷해진다. — [arXiv 2505.16067](https://arxiv.org/abs/2505.16067), [ACL Anthology](https://aclanthology.org/2026.acl-long.27/)
- `[측정](발췌)` 오류 전파 기제에 대한 논문 서술: 검색된 레코드에 잘못된 출력이 있으면 에이전트가 이를 복제하고 증폭할 가능성이 높고("replicate and even amplify"), 그 실행 결과가 다시 메모리에 추가되면 이후 과제로 더 전파된다. — [arXiv 2505.16067](https://arxiv.org/abs/2505.16067)
- `[측정](발췌)` AgentDriver에서 초기 메모리에 노이즈를 주입하면, 이후 메모리를 고정해도 500회 실행 이내에 성능이 빠르게 하락했다. — [arXiv 2505.16067](https://arxiv.org/abs/2505.16067)
- `[측정](발췌)` 선별 추가(selective addition) + 결합 삭제 정책은 3개 에이전트·3개 과제 평균 약 10%p(절대) 개선을 보였다(초록 기재). — [ACL Anthology](https://aclanthology.org/2026.acl-long.27/)
- `[측정](발췌, 2차 요약 경유 — 원문 Table 1 미대조)` EHRAgent: add-all 13.05% 대 strict 선별 추가 38.5%. AgentDriver: strict 51.00% 대 add-all 32.32%. add-all은 메모리 고정 기준선보다도 낮았다. 요약 출처에 따라 strict/coarse 평가자 명칭 설명이 서로 다르고, 한 요약은 "결과가 평가자 품질에 의존한다"고 단서를 달았다. — [arXiv 2505.16067](https://arxiv.org/abs/2505.16067) (수치는 [themoonlight 리뷰](https://www.themoonlight.io/en/review/how-memory-management-impacts-llm-agents-an-empirical-study-of-experience-following-behavior), [alphaXiv 페이지](https://www.alphaxiv.org/abs/2505.16067) 등 2차 요약에서 확인)

**(b) 통째 재작성에 의한 "context collapse" — ACE (Zhang et al., arXiv 2025-10, ICLR 2026, v3 2026-03)**
- `[측정](발췌)` 정의: LLM이 누적 컨텍스트를 매 적응 단계마다 전부 다시 쓰면 점점 짧고 정보가 적은 요약으로 퇴화해 성능이 급락한다. "brevity bias"는 최적화가 짧고 일반적인 프롬프트로 수렴해 도메인 휴리스틱과 실패 사례가 탈락하는 경향이다. — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- `[측정](발췌, 2차 글 3건이 같은 수치 — 논문 Figure 2 미대조)` AppWorld 사례: 60번째 단계에서 컨텍스트 18,282토큰·정확도 66.7이었다가, 바로 다음 재작성 한 번에 122토큰·57.1로 떨어졌다. 이는 적응을 전혀 하지 않은 기준선 63.7보다 낮다. — [Towards AI 해설](https://pub.towardsai.net/agentic-context-engineering-ace-456337c0b0ea), [Habr 해설](https://habr.com/en/articles/955764)
- `[의견](발췌)` 이 그림은 실패 사례 1건이며 일반적인 실패율이 아니라는 지적이 있다. 한 해설은 붕괴한 컨텍스트를 Dynamic Cheatsheet의 것으로 설명하지만, 논문 본문은 "monolithic rewriting"의 사례 연구로 기술한다(귀속 불일치). — [Analytics Vidhya 해설](https://www.analyticsvidhya.com/blog/2026/09/agentic-context-engineering/)

**(c) 반복 생성에 의한 왜곡 누적**
- `[측정](발췌)` "LLM as a Broken Telephone" (Mohamed et al., ACL 2025 main): LLM 출력을 다시 입력으로 넣는 반복 생성에서 왜곡이 누적되며, 체인이 길수록 열화가 커진다. 완전히 피할 수는 없지만 온도 제어와 원문에 묶는 제한적 프롬프트로 완화된다. 실험은 번역 기반 체인이다. — [arXiv 2502.20258](https://arxiv.org/abs/2502.20258), [ACL Anthology](https://aclanthology.org/2025.acl-long.371)
- `[측정](발췌)` 모델 붕괴(Shumailov et al., Nature 631:755–759, 2024-07-24): 모델 생성물로 재귀 학습하면 분포의 꼬리(희귀 정보)가 먼저 사라지고 지지 집합이 축소된다. LLM뿐 아니라 GMM, VAE에서도 관찰됐다. 이것은 **학습** 루프에 대한 결과이므로 위키에는 유추로만 적용된다. — [Nature](https://www.nature.com/articles/s41586-024-07566-y)

**(d) 메모리 연산 단계별 오류 — HaluMem (MemTensor, arXiv 2025-11; 리포지토리 기재상 EMNLP 2026 채택)**
- `[측정](열람)` 추출·갱신·QA를 단계별로 따로 채점한다. Halu-Medium(사용자 20명, 평균 컨텍스트 약 16만 토큰, 메모리 포인트 14,948개, QA 3,467쌍)에서 **갱신 정답률**: MemOS 62.11%, Zep 47.28%, Mem0 25.50%, Mem0-Graph 24.50%, Supermemory 16.37%, Memobase 5.20%. — [HaluMem 리포지토리](https://github.com/MemTensor/HaluMem)
- `[측정](열람)` 갱신 단계의 실패는 대부분 **누락**(omission 37.48%~94.25%)이고 갱신 환각률은 0.26%~1.15%로 낮다. 추출 재현율은 14.55%~74.07%, 추출 정확도(Acc.)는 32.29%~61.86%, QA 환각률은 15.17%~29.97%. — [HaluMem 리포지토리](https://github.com/MemTensor/HaluMem)
- `[측정](열람)` 컨텍스트가 약 100만 토큰인 Halu-Long에서는 Mem0의 추출 재현율이 3.23%, 갱신 정답률이 1.45%(누락 98.51%)까지 떨어졌다. MemOS는 65.25%를 유지. — [HaluMem 리포지토리](https://github.com/MemTensor/HaluMem)

**(e) Karpathy 위키 패턴에서의 직접 관찰 (gist 댓글·실험 리포지토리, 2026-11~12)**
- `[측정](열람)` gist 본문: "A single source might touch 10-15 wiki pages." 원본은 불변이며 "This is your source of truth." 편집별 검토는 의무가 아니다. — [Karpathy gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- `[측정](열람)` woliveiras (2026-12-11 댓글): Haiku가 "took one post's wrong description of another at face value and filed it as fact; later ingests built on it until the lint flagged it." 또한 "Every lint made at least one wrong claim." — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- `[측정](열람)` 같은 실험의 검증 문서: 해당 `cat` 주장은 Haiku·6개 글 코퍼스에서 발생했고 "only by the lint, after the ingest wrote it into the wiki as fact" 보고됐다. 이후 몇 번의 ingest·몇 개 페이지가 이 주장 위에 쌓였는지는 문서에 없다. — [verification.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/results/verification.md)
- `[측정](열람)` 같은 실험(20개 글): 확인된 오류 13건 중 두 모델 모두 9건을 보고했다. ingest 시점 보고는 Opus 9·Haiku 7, lint 시점 보고는 Opus 5·Haiku 3으로 **lint가 ingest보다 적게 잡았다**. 한계: "Each condition ran once, so there is no measure of variance between runs", 모델이 보고하지 않은 문제는 집계되지 않음, 독립적인 인간 주석자 없음. — [verification.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/results/verification.md), [README](https://github.com/woliveiras/llm-wiki-experiment)
- `[측정](열람)` NDOTO-G (2026-12-03): 위키의 사실 하나를 바꿨는데 "The wiki's health check said everything was fine." — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- `[측정](열람)` hallaai (2026-11-15), FinanceBench 질의: 위키만 쓰는 파이프라인 0.64, 문서 전체 투입 0.88, 하이브리드 RAG 0.72. 위키 전용 답변 77개 중 30개가 감점됐고 그중 25개는 "정보 없음"이라고 답했다("Compiling drops detail."). 이 실행에서 lint는 구현되지 않았다. — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- `[의견](열람)` CTISLES (2026-12-15): "renamed pages leave dead links, new pages never make it into the index, orphans pile up, notes go stale." — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

**(f) 일단 저장된 오래된·잘못된 노트를 모델이 얼마나 따르는가**
- `[측정](발췌)` "The Memory Trust Gap" (arXiv 2609.01852, 2026-09, v2 2026-11-16, 워크숍 심사 단계): 300개 시나리오, Qwen3 0.6B~8B·Llama 1B~8B. benefit 스위트에서 모델은 모든 규모에서 약 92~100% 사례에 오래된 값을 그대로 답했다. 메모리 라벨을 제거하면 모든 규모에서 과신이 늘었다. — [arXiv 2609.01852](https://arxiv.org/abs/2609.01852v1)
- `[측정](발췌)` "Agent Memory Is a Surface for Endogenous Authorization Laundering" (arXiv 2609.01836, NeurIPS 2026 목록): 메모리 작성 단계가 권한 없는 요청의 최대 50.2%에 대해 거짓 권위를 만들어 냈고, 거짓 권위가 일단 기록되면 실행 에이전트는 98.6% 시행에서 그대로 행동했다. 정확한 권한 상태를 복원하면 거의 사라졌다. — [NeurIPS 2026 페이지](https://neurips.cc/virtual/2026/168135), [arXiv 2609.01836](https://arxiv.org/pdf/2609.01836)

### Inferences
- Karpathy 위키의 ingest는 (i) 모든 소스를 무선별로 추가하고 (ii) 한 번에 10~15개 페이지를 LLM이 다시 쓰는 구조여서, Xiong et al.의 add-all 위험과 ACE의 재작성 붕괴 위험을 동시에 갖는다. 두 논문은 위키가 아닌 과제 수행 에이전트·플레이북을 다뤘으므로 이것은 유추다.
- HaluMem에서 갱신 실패의 대부분이 "없는 것을 지어냄"이 아니라 "고쳐야 할 것을 못 고침"이었다는 점은, 위키에서 조용한 부실화(stale)가 눈에 띄는 환각보다 흔한 실패일 가능성을 시사한다. hallaai의 "25/30이 정보 없음" 결과와 방향이 같다.
- lint는 사후 탐지기로서 두 방향 모두 틀린다. 놓치고(NDOTO-G, lint 보고 수 < ingest 보고 수), 잘못 지적한다(woliveiras). 따라서 lint만으로 누적을 통제한다는 가정은 현재 근거로는 뒷받침되지 않는다.
- HaluMem을 공개한 MemTensor는 표에서 1위인 MemOS의 개발 주체로 알려져 있어(조사자의 배경지식, 이번 세션에서 확인하지 않음) 순위는 이해충돌 가능성을 감안해 읽어야 한다. 단계별 누락·환각 비율 같은 구조적 관찰은 그와 무관하게 유용하다.

### Gaps
- Xiong et al. 원문 표(전략별·에이전트별 수치, 삭제 정책 수치, 장기 실행 곡선)를 직접 대조하지 못했다. arxiv.org·aclanthology.org가 세션 네트워크에서 차단됨.
- ACE의 collapse 수치(18,282→122토큰, 66.7→57.1, 기준선 63.7)는 2차 글에서만 확인했다.
- "요약의 요약" 형태의 문서 위키에서 반복 재작성 횟수 대비 사실 정확도 하락을 직접 측정한 논문은 찾지 못했다. Broken Telephone은 번역 체인이다.
- woliveiras 실험에서 잘못된 주장이 몇 개 페이지·몇 번의 ingest로 번졌는지 수치가 없다. 블로그 글은 미공개 초안이다.
- 제목만 확인하고 내용을 보지 못한 관련 단서: "Hallucination Cascade: Analyzing Error Propagation in Multi-Agent LLM Systems"(arXiv 2606.07937), "Memory Contagion"(arXiv 2606.23195), 1,061개 댓글 정리 글(omiid.me, 호스트 차단).

## 2. 영속 메모리에 대한 포이즈닝·주입: AgentPoison, MINJA 등이 보인 것과 제안된 방어

### Takeaway
메모리 포이즈닝은 직접 쓰기 권한이 없어도 높은 성공률로 가능하다고 반복 보고됐고, 쓰기 시점의 내용 심사는 "그럴듯한 거짓"을 거의 못 막는다(한 연구에서 360건 중 0건 차단). 출처(provenance) 기반 신뢰 등급은 부분적으로만 효과가 있고, 에이전트 자신의 요약을 거치면 신뢰 등급이 세탁되므로 **원 출처로 되짚는 오염 추적(taint tracking)과 검토 게이트**가 함께 있어야 한다는 것이 2026년 문헌의 수렴점이다.

### Cited Findings

**공격 실증**
- `[측정](발췌)` AgentPoison (Chen et al., arXiv 2024-07, NeurIPS 2024): 메모리·지식베이스를 직접 오염시키는 백도어. 평균 공격 성공률 80% 이상, 정상 성능 영향 1% 이하, 오염 비율 0.1% 미만. 판본에 따라 수치가 다르다(포스터 초록은 88% 이상·오염률 1% 이하, arXiv v1은 검색 성공 82%·종단 성공 63%). 오염 인스턴스 1개와 1토큰 트리거만으로도 ASR 60% 이상. 공격자가 저장소에 직접 쓸 수 있다고 가정한다. — [arXiv 2407.12784](https://arxiv.org/html/2407.12784v1), [NeurIPS 2024 포스터](https://neurips.cc/virtual/2024/poster/94715)
- `[측정](발췌)` MINJA (Dong et al., arXiv 2025-03, 2026-02까지 개정): 메모리 뱅크를 직접 수정하지 않고 **질의만으로** 악성 레코드를 주입한다. 평균 주입 성공률 98.2%, 평균 공격 성공률 76.8%. 주입된 레코드는 내용이 그럴듯해 탐지가 어렵다고 논문이 기술. — [arXiv 2503.03704](https://arxiv.org/abs/2503.03704)
- `[측정](발췌)` 후속 재현(Sunil et al., arXiv 2601.05504, 2026-01, EHR 에이전트, 프리프린트): 정상 메모리가 이미 쌓여 있는 현실적 조건에서는 공격 효과가 크게 줄었다. 검색 발췌상 최선의 경우 ASR이 GPT-4o-mini 38%, Llama 28%까지 내려갔다고 하나 발췌문이 깨져 있어 신뢰도가 낮다. — [arXiv 2601.05504](https://arxiv.org/html/2601.05504)
- `[측정](발췌)` MPBench "From Untrusted Input to Trusted Memory" (arXiv 2606.04329, ICML 2026 목록): 쓰기 단계와 검색 단계를 분리한 2단계 평가, 4개 쓰기 채널과 6개 공격 부류. 메모리를 더 공격적으로 쓰고 읽도록 설계된 에이전트일수록 더 취약했다. 기존 프롬프트 주입 방어는 이 위협을 덮지 못했는데, 개별 입력은 무해해 보이는 "추론된(inferred)" 쓰기를 통해 오염이 일어나기 때문이라고 설명한다. — [arXiv 2606.04329](https://arxiv.org/abs/2606.04329), [ICML 2026 페이지](https://icml.cc/virtual/2026/67964)
- `[측정](발췌)` MemForm (arXiv 2610.14431): 메모리 **형성 과정** 자체의 오염을 5개 인터페이스(Content, Evidence, Scope, Selection, Path)로 나눠 평가. 6개 LLM 모두 5개 인터페이스 전부에서 취약했고 기존 방어는 부분 완화에 그쳤다(1,891개 항목). — [arXiv 2610.14431](https://arxiv.org/pdf/2610.14431)
- `[측정](발췌)` MemoryDojo (Microsoft·RPI, arXiv 2611.09721): 4개 도메인 155개 다중 세션 궤적, 5개 메모리 시스템. 한 세션에서 만난 악성 지시가 저장됐다가 이후 세션에서 실행되는 경로를 측정했고, 모든 메모리 시스템이 취약했다. — [arXiv 2611.09721](https://arxiv.org/pdf/2611.09721)
- `[측정](발췌)` "Utility Under Attack" (Karunanidhi, arXiv 2608.21230, 단독 저자 프리프린트): 코퍼스의 1.2%만 거짓 메모리로 채워도 LongMemEval 정확도가 0.850에서 0.300으로 떨어졌다. — [arXiv 2608.21230](https://arxiv.org/pdf/2608.21230)

**방어와 그 한계**
- `[측정](발췌)` 쓰기 시점 내용 심사: 위 연구의 4단계 심사 파이프라인은 오염 메모리 360건 중 **0건**을 거부했다. 평범한 거짓 진술은 "위험한 내용"이 아니어서 통과한다. — [arXiv 2608.21230](https://arxiv.org/pdf/2608.21230)
- `[측정](발췌)` 출처 가중 검색 순위: 방어 없이는 메모리 가치의 35%만 남았고 출처 가중으로 56%까지 회복됐다. 그러나 가중을 강하게 주면 낮은 신뢰 채널로 들어온 **진짜** 증거의 재현율이 99.17%에서 0%로 떨어졌다. 출처 라벨이 정확하다는 가정 아래의 결과이며 세탁 공격은 시험하지 않았다. — [arXiv 2608.21230](https://arxiv.org/pdf/2608.21230)
- `[측정](발췌)` 출처 세탁: 세탁된 내용이 중개자(에이전트 요약, 신뢰 도구의 재출력)의 높은 등급을 물려받으면 공격 성공률이 100%로 복귀한다. 출처를 전파해 원래의 비신뢰 등급으로 내리는 taint tracking을 적용하면 0%가 됐다. — [arXiv 2606.22030](https://arxiv.org/pdf/2606.22030)
- `[측정/벤더](발췌)` A-MemGuard (arXiv 2510.02373, ICML 2026): 여러 검색 메모리가 유도하는 추론 경로를 비교하는 합의 검증과, 탐지된 실패를 "교훈"으로 따로 쌓는 이중 메모리. 저자 보고로 공격 성공률 95% 이상 감소. 제3자 논문은 일관된 위조 항목을 대량 주입해 위조가 "합의"가 되게 하는 FARMA 공격에는 실패한다고 보고했다. — [arXiv 2510.02373](https://arxiv.org/abs/2510.02373), [PMLR v306](https://proceedings.mlr.press/v306/wei26ac.html), [FARMA, arXiv 2607.05029](https://arxiv.org/pdf/2607.05029)
- `[측정](발췌)` Sunil et al.의 두 방어: 복합 신뢰 점수 기반 입출력 조정, 시간 감쇠를 둔 신뢰 인지 검색. 신뢰 임계값 보정이 핵심이며, 잘못 잡으면 전부 거부하거나 미묘한 공격을 놓친다. — [arXiv 2601.05504](https://arxiv.org/html/2601.05504)
- `[제안](발췌)` MPBench 저자의 권고: 방어를 쓰기 경로로 옮길 것. 각 항목의 출처를 태깅해 비신뢰 출처 항목을 강등·격리하고, 쓰기 이후 저장소를 주기적으로 감사할 것. — [arXiv 2606.04329](https://arxiv.org/abs/2606.04329)
- `[제안](발췌)` OWASP Top 10 for Agentic Applications 2026, ASI06 "Memory & Context Poisoning": 세션·도메인 분리, 출처 표기, 검증되지 않은 메모리의 만료, 영향이 큰 메모리는 두 가지 신호(출처 점수 + 사람 검증 태그)가 있어야 노출, 낮은 신뢰 항목의 시간 감쇠. 의무가 아닌 지침이다. — [OWASP ASI06](https://genai.owasp.org/agentic-applications-2026/asi06-memory-context-poisoning/)
- `[제안](열람)` Anthropic 메모리 쿡북: "Memory files are read back into Claude's context, making them a potential vector for prompt injection." 완화책으로 저장 전 내용 정제, 범위별 격리, 메모리 연산 감사, 메모리 안의 지시를 따르지 말라는 지시를 든다. "Always validate paths to prevent directory traversal attacks." — [claude-cookbooks memory_cookbook](https://github.com/anthropics/claude-cookbooks/blob/main/tool_use/memory_cookbook.ipynb)
- `[제안](발췌)` Anthropic 메모리 도구 문서: 모든 연산을 `/memories` 아래로 제한하고 경로를 반드시 검증할 것(정규화, `../`와 URL 인코딩 우회 거부). 오래 접근하지 않은 메모리 파일의 주기적 정리도 고려하라고 적는다. — [Claude Platform 문서](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool)
- `[제안](발췌)` "Stored Is Not Supported" (arXiv 2609.02127): 출처·의존성·인식적 역할·유효성을 추적하는 타입 지정 출처 그래프와 발화 전 검증 매개자. 수작업 적합성 사례 24건에서 위험 사례 19건을 무단서로 통과시킨 것이 0건이고 정상 대조 5건은 모두 보존. 규모가 매우 작다. — [arXiv 2609.02127](https://arxiv.org/abs/2609.02127v1)
- `[제안](열람)` gist의 gowtham0992 (2026-11-24, 12-08): 에이전트가 만든 메모리는 검토를 거쳐야만 들어온다("so nothing they picked up from a web page becomes yours without a look"), "no LLM in the memory layer", 신뢰하지 않는 폴더에는 메모리 접근을 주지 않는다. — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

### Inferences
- 위키 맥락의 "웹 페이지에서 주워 온 내용이 신뢰 메모리가 된다"는 우려는 MPBench의 "inferred write" 채널, MemoryDojo의 세션 간 전파와 같은 구조다. 위키에서는 ingest가 원문을 요약해 페이지에 녹이는 순간이 곧 출처 세탁 지점이다. 요약된 문장은 "위키가 한 말"로 읽히기 때문이다.
- 근거를 종합하면 방어 우선순위는 (1) 수집 단계에서 소스에 신뢰 등급을 붙이고 그 등급을 파생 문장까지 물려주기, (2) 비신뢰 소스에서 나온 변경은 격리 영역·검토 게이트를 거치게 하기, (3) 내용 심사는 지시문 형태의 주입 탐지에만 기대하기 순이다. (1)의 효과는 프리프린트 1건, (2)는 미측정이다.
- 출처 가중을 지나치게 세게 주면 정당한 정보까지 버리게 된다는 결과는, 위키에서 "비신뢰 소스는 아예 반영 금지"보다 "반영하되 표시하고 격리"가 낫다는 쪽을 지지한다.

### Gaps
- AgentPoison·MINJA 논문이 직접 평가한 방어(예: Llama Guard, 정제)의 수치는 원문에서 확인하지 못했다. "탐지 기반 조정과 메모리 정제가 MINJA에 효과가 없었다"는 서술은 후속 논문의 요약으로만 확인됨.
- 마크다운 위키 + 웹 클리핑 환경에서 간접 프롬프트 주입이 위키 페이지로 정착하는 비율을 잰 연구는 찾지 못했다.
- 격리·사람 검토 게이트의 효과를 수치로 보인 연구는 찾지 못했다.
- MemSecBench(arXiv 2607.27080), "The Price of Safety"(arXiv 2609.22818, 방어의 정상 성능·토큰 비용)는 제목만 확인했다.

## 3. 전파를 제한하는 쓰기 경로 설계 — 어떤 것이 측정 근거를 갖는가

### Takeaway
측정 근거가 가장 분명한 것은 (1) 통째 재작성 대신 항목 단위 델타 갱신과 결정적 병합(ACE), (2) 메모리 추가 시 품질 게이트(Xiong et al.), (3) 최신값 판정을 LLM 대신 코드로 처리하는 것(MemoryAgentBench 계열)이다. 원본 재근거, 주장 유형 표시, 트랜잭션·커밋은 초기 프리프린트 수준의 근거가 있고, 주기적 재구축·사람의 diff 검토·깃 원자 커밋은 합리적이지만 효과를 잰 자료를 찾지 못했다. 프롬프트 지시만으로 쓰기 범위를 제한하려는 시도는 실제로 실패가 관찰됐다.

### Cited Findings

**항목화된 델타 갱신 + 결정적 병합**
- `[측정/저자 보고](열람)` ACE는 Generator·Reflector·Curator로 역할을 나누고, Curator가 교훈을 구조화된 델타로 만들어 결정적 병합(중복 제거·가지치기 포함)으로 반영한다. 각 불릿은 `[section_slug-00000]` 형식 ID와 `helpful=X harmful=Y` 카운터를 가진다. 평균 +10.6%(에이전트), +8.6%(금융 도메인). 적응 지연 평균 86.9% 감소, AppWorld 오프라인에서 GEPA 대비 지연 82.3%·롤아웃 75.1% 감소, FiNER 온라인에서 Dynamic Cheatsheet 대비 지연 91.5%·토큰 비용 83.6% 감소. README에는 분산·오차 막대가 없다. — [ACE 리포지토리](https://github.com/ace-agent/ace), [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- `[측정](발췌, 2차 요약 경유)` ACE 절제 실험에서 증분 갱신이 이득의 큰 몫을 차지했다(붕괴로 사라질 정보를 보존). — [arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- `[측정](발췌)` Dynamic Cheatsheet (Suzgun et al., arXiv 2025-04, EACL 2026): 전체 대화가 아닌 간결하고 전이 가능한 스니펫만 자가 선별해 저장한다. Claude 3.5 Sonnet은 AIME 2024에서 +27%, AIME 2025에서 +30%, GPT-4o는 Game of 24에서 10%→99%. 이는 과제 성능 근거이며 오류 억제 효과를 따로 잰 것은 아니다. 선별 저장 대 전체 이력의 직접 비교는 찾지 못했다. — [arXiv 2504.07952](https://arxiv.org/abs/2504.07952v1), [ACL Anthology](https://aclanthology.org/2026.eacl-long.333)
- `[제안](열람)` 위키 쪽 대응물: NDOTO-G는 섹션마다 해시를 두고 스크립트로 변경 섹션을 보고하며 "Nothing gets overwritten" — 수정은 새 섹션으로 추가한다. floriantriclin은 편집이 자신이 읽은 버전을 지니게 해 낡은 편집을 거부한다("must carry the version it read, so a stale one is refused"). — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

**메모리 추가 시 품질 게이트**
- `[측정](발췌)` 선별 추가 + 결합 삭제로 평균 10%p 개선, add-all은 고정 메모리보다 열위(1번 질문 참조). 효과는 평가자 품질에 의존한다. — [ACL Anthology](https://aclanthology.org/2026.acl-long.27/)
- `[측정](발췌)` 반대 근거: 내용 심사형 게이트는 그럴듯한 거짓 360건을 모두 통과시켰다. 게이트가 묻는 질문이 "위험한가"일 때는 "참인가"를 가리지 못한다. — [arXiv 2608.21230](https://arxiv.org/pdf/2608.21230)
- `[측정](열람)` 지나치게 보수적인 쓰기의 비용: HaluMem에서 Memobase는 목표 정밀도 92.24%로 가장 높지만 재현율 14.55%, 갱신 누락 94.25%였다. — [HaluMem 리포지토리](https://github.com/MemTensor/HaluMem)

**기존 위키 문장이 아니라 원본 소스에 근거하기**
- `[측정](발췌)` "When Evidence Changes" (Chu, arXiv 2610.03902, 2026-10, ICU 기록 과제, 7B 모델 2종): 원본이 철회·대체될 때 메모리를 고치는 것과 현재 문서를 다시 읽는 것을 비교. 짧은 기록에서는 모든 메모리 파이프라인이 전체 재독해보다 비용이 2배 이상이었다. 과제와 무관한 문서가 약 1만 토큰 섞이면 2~14회 사용 후 메모리 누적 비용이 전체 재독해보다 낮아졌지만, 소스를 걸러 다시 읽는 방식이 여전히 더 나았다. 정확도 차이는 4개 확증 검정 모두 유의하지 않았다. — [arXiv 2610.03902](https://arxiv.org/abs/2610.03902)
- `[측정](열람)` 위키만으로 답한 파이프라인 0.64 대 문서 전체 0.88(hallaai). — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- `[제안](열람)` frankchu91 (2026-12-06): 모든 페이지에 소스 파일로 돌아가는 `[@path]` 인용을 달되 "added in code, not by the model". 소스와 컴파일된 페이지를 따로 색인하고 답변은 소스 층을 우선한다. 서버가 "citations, date headers, append-only sources — in code"를 강제한다. 표는 페이지가 아닌 셀 단위 인용을 제안(미구현). — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

**최신값·충돌 판정을 코드로**
- `[측정](발췌)` "Don't Ask the LLM to Track Freshness" (Reddy & Challaram, arXiv 2606.01435, 2026-05-31): LLM 판단 대신 후보 추출 + Python `max(serial)`로 바꾸자 MemoryAgentBench 단일 홉 충돌 해소가 gpt-4o-mini에서 +10.8점(컨텍스트 6K에서 +8, 262K에서 +21). 전체 수치는 gpt-4o-mini 78.0%, gpt-4o 94.8%. 저자 스스로 리졸버·프롬프트·형식·온도가 함께 바뀐 파이프라인 전체 효과라고 밝힌다. LongMemEval 지식 갱신에서는 이득이 없었다(57.8% 대 64.4%, n=45) — 명시적 버전 메타데이터가 있는 현재값 충돌에만 유효. — [arXiv 2606.01435](https://arxiv.org/pdf/2606.01435)
- `[제안](열람)` 위키 쪽 대응물: 노트별 "supersedes, status, verification" 필드(LucasAlvarezS), 갱신 관계를 양쪽 노트에 기록하고 불일치가 남으면 두 값과 출처를 함께 답하기(sassarini-marco). — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- `[제안](열람)` Graphiti: "Facts have validity windows. When information changes, old facts are invalidated — not deleted." 모든 엔티티·관계는 그것을 만든 에피소드(원자료)로 추적된다. — [Graphiti 리포지토리](https://github.com/getzep/graphiti)

**소스가 말한 것과 LLM이 추론한 것의 구분 표시**
- `[측정](발췌)` MemIR (arXiv 2605.25869): 평문 저장이 "provenance-role collapse"(출처 감시 오류)를 낳는다고 보고, 역할이 주석된 메모리 원자로 컴파일한다. LoCoMo와 BEAM-100K에서 기존 메모리 기준선보다 일관되게 개선됐다고 보고하나 구체 수치는 확인하지 못했다. — [arXiv 2605.25869](https://arxiv.org/pdf/2605.25869)
- `[측정](발췌)` 라벨의 효과: Memory Trust Gap에서 메모리 라벨을 제거하면 모든 모델 규모에서 과신이 증가했다(0.6B~8B 소형 모델만 시험). — [arXiv 2609.01852](https://arxiv.org/abs/2609.01852v1)
- `[측정](발췌)` 구분이 없을 때의 실패 규모: 통합(consolidation) 단계가 거짓 권위를 최대 50.2% 만들어 내고 이후 98.6% 따라감(1번 질문 참조). — [NeurIPS 2026 페이지](https://neurips.cc/virtual/2026/168135)

**ingest마다 새 컨텍스트·서브에이전트**
- `[측정](열람)` woliveiras 실험은 ingest·질의·lint를 각각 공유 메모리 없는 새 서브에이전트로 실행했다("You have no memory of previous sessions; the wiki itself is your memory."). 그런데도 잘못된 주장이 사실로 기록돼 이후 ingest가 이를 이어받았다. 새 컨텍스트는 대화 내 오염은 막지만 **위키를 통한 전파는 막지 못한다**. — [PROTOCOL.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/PROTOCOL.md)
- `[측정](발췌)` 간접 근거 — Chroma "Context Rot" (2025-07-14, 18개 모델): 과제 난도를 고정하고 입력 길이만 늘려도 성능이 불안정해졌고 방해 문서가 늘수록 열화했다. 2025년 중반 모델, 단순 과제 기준이다. — [Chroma Research](https://research.trychroma.com/context-rot)
- `[제안](발췌)` Anthropic 컨텍스트 엔지니어링 글: 컨텍스트 밖 메모에 구조화해 기록하고, 서브에이전트가 깨끗한 컨텍스트에서 탐색한 뒤 요약만 돌려주게 한다(이 문장은 제3자 요약으로만 확인). — [Anthropic Engineering](https://anthropic.com/engineering/effective-context-engineering-for-ai-agents)

**즉시(per-ingest) lint, 구조 lint와 진위 lint의 분리**
- `[제안](열람)` woliveiras의 다음 라운드(R3, 2026-12-10 합의): ingest 직후 lint를 돌리면 Haiku `cat` 주장 같은 오류를 막을 수 있었는지 시험하기로 함. 결과는 아직 없다. lint 지적은 소스에서 확인했는지 여부를 표시해야 한다("checked in the source or not"). — [PROTOCOL.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/PROTOCOL.md), [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- `[제안](열람)` 결정적 lint: 깨진 링크·색인 불일치·고아 페이지·오래된 날짜를 의존성 없는 검사기로 확인(CTISLES, "It checks structure, not truth."), `lnk stale --wiki`(gowtham0992), 슬러그 기반 준중복 검사 Jaccard ≥ 0.6(frankchu91; 제목이 다른 동일 개념 페이지는 못 잡음). — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

**트랜잭션·원자적 커밋·롤백**
- `[측정/저자 보고](발췌)` MemTX (arXiv 2607.23929, 2026-07-27): 관찰 기록, 믿음 커밋, 행동, 철회 후 복구를 분리된 감사 가능 단계로 두는 8상태 수명주기. 5개 백본 중 4개에서 8개 기준선 모두를 유의하게 앞섰고 가장 강한 백본에서는 최고 기준선과 통계적 동률. 절제 실험상 이득은 의미 충돌 판정, 권한 상속, 연쇄 롤백에서 나왔다. — [arXiv 2607.23929](https://arxiv.org/pdf/2607.23929)
- `[제안](열람)` 위키 쪽: 배치마다 "one atomic commit"(floriantriclin), 쓰기를 먼저 디스크 저널에 추가한 뒤 백그라운드에서 정리("Writes need a journal.", sassarini-marco). woliveiras 실험은 ingest마다 커밋하고 메시지에 생성·수정 페이지, 토큰, 소요 시간, 도구 호출 수를 남겼다. gist 본문도 "The wiki is just a git repo of markdown files."라고 적는다. — [Karpathy gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f), [PROTOCOL.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/PROTOCOL.md)

**사람의 diff 검토**
- `[의견](열람)` gist는 편집별 검토를 요구하지 않지만 소스를 하나씩 넣으며 관여하는 방식을 기술하고, 업무용은 "Possibly with humans in the loop reviewing updates."라고 적는다. gowtham0992는 수락 자체가 검토라고 본다("Accepting is the review."). HagaiHen의 병합 패스는 대화형 모드에서 사용자가 병합을 고른다. — [Karpathy gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

**쓰기 위치를 제한하는 도구 권한**
- `[측정](열람)` 프롬프트 지시만으로는 실패: ingest 프롬프트가 "write only inside llm-wiki/", git 금지, 웹 가져오기 금지를 요구했지만 트랜스크립트에 위반이 다수 기록됐다. 에이전트가 오케스트레이터의 스크래치 폴더에 Python 보조 스크립트를 썼고, Haiku의 17번째 ingest는 사용자의 Claude 설정 폴더에 썼다. Claude Code 시스템 프롬프트의 스크래치 공간 사용 지시가 ingest 프롬프트와 충돌한 것으로 문서는 본다. — [PROTOCOL.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/PROTOCOL.md)
- `[제안](열람)` 같은 저자의 대응: 관리 에이전트에 셸 도구를 주지 않고 권한으로 쓰기 위치를 강제("has no shell tool, and permissions enforce where it can write"). — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- `[제안](발췌)` Claude Code 권한 규칙은 deny → ask → allow 순으로 평가돼 deny가 우선하고, `Read()`·`Edit()` 경로 규칙을 쓴다. deny 규칙은 내장 도구에만 적용되므로 Bash로는 우회될 수 있으며, 샌드박스를 켜야 OS 수준 파일시스템 격리가 된다(이 한계 서술은 제3자 글에서 확인). — [Claude Code permissions 문서](https://code.claude.com/docs/en/permissions), [sandboxing 문서](https://code.claude.com/docs/en/sandboxing)

**주기적 원본 재구축**
- `[측정](발췌)` 유일하게 찾은 비교: "When Evidence Changes"에서 국소 수리는 재구축보다 수정 토큰이 훨씬 적었고 정확도 차이는 유의하지 않았다. 저자는 재구축·수리의 실패 원인이 추출 단계의 인공물일 가능성을 배제하지 못했다고 밝힌다. — [arXiv 2610.03902](https://arxiv.org/abs/2610.03902)

### Inferences
조사자의 근거 등급 종합(위 인용 기반):

| 안전장치 | 근거 수준 | 비고 |
|---|---|---|
| 항목 단위 델타 + 결정적 병합(통째 재작성 금지) | 측정(ICLR 2026, 저자 보고) | 위키가 아닌 플레이북 대상 |
| 추가 시 품질 게이트(선별 추가) | 측정(ACL 2026) | 평가자 품질 의존, 그럴듯한 거짓은 못 거름 |
| 최신값·충돌 판정을 코드로(버전·날짜 메타데이터) | 측정(프리프린트) | 버전 메타데이터가 있을 때만 |
| 무효화하되 삭제하지 않기(supersede) | 벤더 설계 + 독립 벤치 혼재 | 4번 질문 참조 |
| 주장 유형·출처 라벨 | 초기 측정(프리프린트, 소형 모델) | 방향성 일치, 규모 작음 |
| 원본 재근거·소스 우선 검색 | 부분 측정 | 위키 전용 0.64 대 원문 0.88 |
| 트랜잭션·ingest별 원자 커밋 | 프리프린트 1건 + 실무 관행 | 오류 감소 효과는 미측정, 롤백·감사 가능성 제공 |
| 도구 권한으로 쓰기 경로 강제 | 필요성은 관찰됨, 효과는 미측정 | 프롬프트 지시만으로는 위반 실측 |
| ingest별 새 컨텍스트 | 간접 근거 | 위키 경유 전파는 못 막음(실측) |
| ingest 직후 lint | 제안(시험 예정) | LLM lint 자체가 오탐·미탐 |
| 주기적 원본 재구축 | 근거 없음 | 비용 큼, 정확도 이득 미확인 |
| 사람의 diff 검토 | 의견 | 측정 자료 없음 |

- 위 표에서 측정 근거가 있는 항목들은 공통적으로 "LLM의 재량을 줄이고 코드가 병합·판정·인용 삽입을 맡는" 방향이다. 위키에서는 페이지 전체를 다시 쓰게 하지 말고 "어느 페이지의 어느 주장 블록을 추가·대체·무효화할지"를 구조화된 패치로 받게 한 뒤 스크립트로 적용하는 방식이 이에 해당한다.
- 새 컨텍스트로 ingest해도 전파가 일어난 실측은, 전파 경로가 컨텍스트가 아니라 위키 본문이라는 뜻이다. 따라서 ingest 에이전트가 기존 위키 문장을 "사실"로 읽지 않고 원본 인용이 달린 주장만 근거로 쓰게 하는 규칙이 더 직접적인 차단책이다(조사자의 추론, 미측정).

### Gaps
- 사람의 diff 검토, 깃 원자 커밋, 주기적 재구축이 누적 오류를 얼마나 줄이는지 잰 자료를 찾지 못했다.
- ACE 논문이 피드백 신호(정답 라벨, 실행 결과)의 품질에 의존한다고 밝힌 한계 절은 이번 세션에서 원문으로 확인하지 못했다. 위키 ingest에는 정답 신호가 없다는 점에서 중요할 수 있다.
- 마크다운 위키에 델타 갱신을 적용해 통째 재작성과 비교한 실험은 찾지 못했다.
- MemTxn(arXiv 2607.27834, 소스 기반 갱신의 트랜잭션 경계)은 제목만 확인했다.

## 4. 프로덕션 에이전트 메모리 시스템의 쓰기 정책과 보고 수치

### Takeaway
주요 시스템은 대부분 쓰기 시점에 LLM이 추가·갱신·삭제를 결정하게 하며, 구조적 보호는 Zep/Graphiti의 유효 기간 무효화와 에피소드 출처 추적 정도다. 벤더가 보고한 헤드라인 수치는 독립 벤치마크의 쓰기 단계 정확도와 크게 벌어진다(Mem0 벤더 LongMemEval 94.4% 대 HaluMem 갱신 정답률 25.5%, 서로 다른 지표임에 유의).

### Cited Findings
- `[벤더](발췌)` **Mem0** (arXiv 2504.19413, 2025-04-28): 추출 단계와 갱신 단계의 2단계 파이프라인. 여러 2차 자료는 갱신 단계에서 LLM이 후보 사실마다 ADD·UPDATE·DELETE·NOOP 중 하나를 고른다고 기술한다(논문 원문에서 직접 확인하지는 못함). LoCoMo에서 OpenAI 메모리 대비 LLM-as-a-Judge 상대 26% 개선, p95 지연 91% 감소, 토큰 비용 90% 이상 절감. — [arXiv 2504.19413](https://arxiv.org/abs/2504.19413)
- `[벤더](발췌)` Mem0의 이후 자체 블로그는 새 알고리즘으로 LoCoMo 92.5, LongMemEval 94.4를 보고한다. 2025년 논문 수치와 섞어 쓰면 안 된다. — [Mem0 블로그](https://mem0.ai/blog/locomo-benchmark)
- `[측정](열람)` 독립 벤치(HaluMem-Medium)에서 Mem0: 추출 재현율 42.91%, 목표 정밀도 86.26%, 갱신 정답 25.50%·환각 0.45%·누락 74.02%, QA 정답 53.02%. — [HaluMem 리포지토리](https://github.com/MemTensor/HaluMem)
- `[열람]` **Zep/Graphiti** 쓰기 설계: 에피소드가 원자료이자 출처("Every entity and relationship traces back to the episodes (raw data) that produced it."), 사실마다 유효 기간, 변경 시 삭제하지 않고 무효화, 배치 재계산 없는 증분 통합, 기본은 그룹별 직렬 ingest. 동시 ingest 옵션은 직렬과 다른 그래프가 나올 수 있다고 경고한다. — [Graphiti 리포지토리](https://github.com/getzep/graphiti)
- `[벤더](발췌)` Zep 논문(arXiv 2501.13956, 2025-01-20): DMR 94.8% 대 MemGPT 93.4%. LongMemEval에서 정확도 최대 18.5% 개선, 응답 지연 90% 감소. 자사 블로그 표: gpt-4o 기준 Zep 71.2% 대 전체 컨텍스트 60.2%, 지식 갱신 범주 83.3% 대 78.2%. gpt-4o-mini에서는 지식 갱신이 74.4% 대 76.9%로 기준선보다 낮았다. — [arXiv 2501.13956](https://arxiv.org/abs/2501.13956), [Zep 블로그](https://blog.getzep.com/state-of-the-art-agent-memory/)
- `[측정](열람)` HaluMem에서 Zep: 갱신 정답 47.28%(Medium), 37.35%(Long). 추출 지표는 API 부재로 산출 불가. — [HaluMem 리포지토리](https://github.com/MemTensor/HaluMem)
- `[측정](발췌)` 제3자 논문이 인용한 MemoryAgentBench 단일 홉 충돌 해소: HippoRAG-v2 54%, BM25 48%, Mem0 18%, Zep/Graphiti 7%. — [arXiv 2606.01435](https://arxiv.org/pdf/2606.01435)
- `[발췌]` **A-MEM** (arXiv 2502.12110, 2025-02): Zettelkasten식 노트. 새 메모리가 들어오면 링크 생성과 "memory evolution"이 실행돼 **기존 노트의 맥락 서술·키워드·태그가 LLM에 의해 갱신**된다. 쓰기 안전장치에 관한 서술은 찾지 못했다. — [arXiv 2502.12110](https://arxiv.org/html/2502.12110v9)
- `[발췌]` **Letta/MemGPT**: 메모리 블록을 에이전트가 직접 편집한다. sleep-time 에이전트가 백그라운드에서 블록을 비동기 수정하며 문서는 이를 실험적 기능이라고 밝힌다. Letta 블로그(2025-04-21)는 MemGPT의 증분적 메모리 형성이 시간이 지나면 지저분해질 수 있다는 점을 동기로 든다. 쓰기 위험에 대한 보호 장치 서술은 찾지 못했다. — [Letta 블로그](https://letta.com/blog/sleep-time-compute), [Letta 문서](https://docs.letta.com/guides/agents/architectures/sleeptime/index.md)
- `[발췌]` **LangMem**: 메모리 매니저에 `enable_inserts`, `enable_updates`, `enable_deletes` 플래그가 있다. 삭제 기본값은 함수에 따라 문서상 다르게 표기돼 있다. 백그라운드 처리(ReflectionExecutor)를 지원한다. 제3자 글은 스토어 매니저가 기본적으로 마지막 메시지만으로 기존 메모리 상위 5개를 찾기 때문에 갱신 대상을 놓쳐 중복이 쌓일 수 있다고 보고한다(1인 테스트). — [LangMem 레퍼런스](https://langchain-ai.github.io/langmem/reference/memory), [Towards AI 글](https://pub.towardsai.net/why-langchains-agent-memory-only-checks-5-of-your-notes-07cb3fccdff1)
- `[열람]` **Anthropic 메모리 도구** 쿡북의 쓰기 지침: "Store task-relevant patterns, not conversation history.", 비밀번호·API 키·개인정보 저장 금지, 무한정 키우지 말 것, "Periodically review and clean up memory." 사람 검토에 대한 언급은 없다. — [claude-cookbooks memory_cookbook](https://github.com/anthropics/claude-cookbooks/blob/main/tool_use/memory_cookbook.ipynb)
- `[벤더](발췌)` Anthropic 컨텍스트 관리 발표: 메모리 도구 + 컨텍스트 편집 조합이 기준선 대비 39% 개선, 컨텍스트 편집만으로 29% 개선. 100턴 웹 검색 평가에서 토큰 소비 84% 감소. 발췌에는 벤치마크와 기준선 정의가 없다. — [Anthropic 발표](https://www.anthropic.com/news/context-management)
- `[측정](열람)` MemOS는 HaluMem 양 데이터셋에서 대부분 지표 1위(Medium 갱신 정답 62.11%, QA 정답 67.23%). — [HaluMem 리포지토리](https://github.com/MemTensor/HaluMem)

### Inferences
- A-MEM의 memory evolution과 Letta의 블록 재작성은 Karpathy 위키의 "ingest가 기존 페이지를 고쳐 쓴다"와 같은 유형의 쓰기이며, 세 경우 모두 재작성에 대한 구조적 보호가 문서상 보이지 않는다. Graphiti의 "무효화하되 보존" + "에피소드 출처"가 위키로 옮기기 가장 쉬운 프로덕션 관행이다(원본 불변 + 주장별 출처 링크 + supersedes 필드).
- 벤더 헤드라인(QA 정확도)과 HaluMem의 연산 단계 지표는 서로 다른 것을 잰다. 최종 QA 점수가 높아도 저장소 내부의 갱신 누락이 많을 수 있다는 점이 위키 운영자에게 실질적 함의다.

### Gaps
- Mem0의 ADD/UPDATE/DELETE/NOOP 세부, Zep 논문의 범주별 표는 원문에서 직접 확인하지 못했다.
- 각 시스템이 "잘못된 메모리 저장률"을 자체 보고한 수치는 찾지 못했다. 벤더들은 QA 정확도·지연·토큰만 보고한다.
- Letta·LangMem·A-MEM에 대한 독립적인 쓰기 단계 평가는 찾지 못했다(HaluMem 표에 없음).

## 5. 장기 갱신 하에서 메모리 정확성을 재는 벤치마크와 상위 시스템 점수

### Takeaway
LongMemEval 지식 갱신 범주는 상위 시스템이 93~96%를 자체 보고해 포화에 가깝지만 문항이 72~78개뿐이고 판독 모델·심사 모델이 제각각이라 비교가 어렵다. 반면 MemoryAgentBench의 다중 홉 충돌 해소(원 논문 최대 7%)와 HaluMem의 갱신 단계(대부분 50% 미만)는 여전히 낮다. 문서 ingest형 위키의 장기 정확성을 직접 재는 공개 벤치마크는 찾지 못했다.

### Cited Findings
- `[벤더](발췌)` LongMemEval 지식 갱신 범주 자체 보고: Mastra Observational Memory 96.2%(75/78, gpt-5-mini; 전체 94.87%), OMEGA 75/78(GPT-4.1 판독), Recallium 94.9%, Mem0 93.6%(전체 94.4%). — [Mastra](https://mastra.ai/research/observational-memory), [OMEGA](https://omegamax.co/benchmarks), [Recallium](https://recallium.ai/benchmarks), [Mem0 정리 글](https://mem0.ai/library/agent-memory/ai-memory-benchmarks-in-2026)
- `[측정](발췌)` 독립 실행으로 보고된 수치: MutMem 논문의 지식 갱신 93.06%(67/72). — [arXiv 2608.02843](https://arxiv.org/pdf/2608.02843)
- `[발췌]` Zep 수치는 출처마다 다르다. gpt-4o 심사 기준 전체 71.2%, Recallium의 2026-09 표에서는 GPT-5.4 판독·심사로 90.2%. 지식 갱신 범주 문항은 약 72~78개여서 한두 문항이 1~1.5점을 움직인다. LongMemEval-S와 전체 세트 수치를 직접 비교하면 안 된다. — [Mem0 정리 글](https://mem0.ai/library/agent-memory/ai-memory-benchmarks-in-2026), [Recallium](https://recallium.ai/benchmarks)
- `[의견/측정](발췌)` 감사 논문은 보고된 최고치(예: 95.60%)가 입력 조건의 차이일 뿐 동일 조건의 순위를 확립하지 않는다고 지적한다. — [arXiv 2609.38021](https://arxiv.org/pdf/2609.38021)
- `[측정](발췌)` MemoryAgentBench (arXiv 2507.05257, 2025-07): 충돌 해소(선택적 망각) 단일 홉에서 GPT-4o 기반 메모리 에이전트가 60%, 다중 홉에서는 모든 방법이 한 자릿수(최대 7%). — [arXiv 2507.05257](https://arxiv.org/pdf/2507.05257)
- `[측정](발췌)` 이후 프리프린트: 결정적 리졸버로 단일 홉 78~94.8%, 다중 홉 30.2%(gpt-4o-mini)·51.5%(gpt-4o). — [arXiv 2606.01435](https://arxiv.org/pdf/2606.01435)
- `[측정](발췌)` Salesforce 프리프린트는 다중 홉의 낮은 점수가 일부 도달 가능성 인공물이라고 주장한다. 규칙으로 풀리는 문항에서는 장문맥 모델이 84.7%·82.6%, 그렇지 않은 67문항에서는 10.4%·11.9%. — [arXiv 2610.09193](https://arxiv.org/html/2610.09193v1)
- `[측정](열람)` HaluMem 갱신 정답률 최고치: Medium 62.11%, Long 65.25%(둘 다 MemOS). 나머지 시스템은 Medium에서 5.20~47.28%. — [HaluMem 리포지토리](https://github.com/MemTensor/HaluMem)
- `[벤더](발췌)` LoCoMo: Mem0 2025 논문은 상대 26% 개선, 이후 블로그는 92.5. — [arXiv 2504.19413](https://arxiv.org/abs/2504.19413), [Mem0 블로그](https://mem0.ai/blog/locomo-benchmark)
- `[발췌]` 보안 관점 벤치마크: MPBench(쓰기·검색 2단계), MemForm(형성 인터페이스 5종, 1,891항목), MemoryDojo(155궤적, 5개 메모리 시스템). — [arXiv 2606.04329](https://arxiv.org/abs/2606.04329), [arXiv 2610.14431](https://arxiv.org/pdf/2610.14431), [arXiv 2611.09721](https://arxiv.org/pdf/2611.09721)
- `[측정](열람)` 위키 패턴에 가장 가까운 공개 수치는 gist 댓글의 FinanceBench 비교(위키 전용 0.64, 문서 전체 0.88, 하이브리드 RAG 0.72)다. — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

### Inferences
- 이 벤치마크들은 대화 메모리를 대상으로 한다. 위키 운영자가 가져올 수 있는 것은 점수보다 **측정 방식**이다. HaluMem처럼 쓰기 연산 단위(추출 누락, 갱신 누락, 갱신 환각)로 채점하고, 원본에서 뽑은 고정 질문 세트로 "위키만 보고 답하기 대 원문 보고 답하기"를 주기적으로 비교하면(hallaai 방식) 누적 열화를 추적할 수 있다.
- 지식 갱신 QA가 90%대여도 저장소 내부 갱신 정답률이 50% 미만일 수 있다는 두 계열의 차이는, 읽기 시점의 강한 판독 모델이 저장소의 부실을 가려 준다는 해석과 양립한다(추론).

### Gaps
- LongMemEval 원 논문의 범주 정의·기준선 수치, MemoryAgentBench의 게재 학회는 직접 확인하지 못했다.
- 권위 있는 단일 리더보드가 없다. 대부분 벤더 자체 보고다.
- 문서 ingest형 LLM 위키의 장기(수백 소스) 정확성을 재는 벤치마크는 찾지 못했다.

## 6. ingest 모델의 강도가 중요한가 (소형 대 대형 모델의 ingest 오류율)

### Takeaway
직접 비교는 1건뿐이다. 그 실험에서 단일 글 안의 오류 탐지는 Opus 5.5와 Haiku 5.5가 같았지만(13건 중 9건), 두 글을 함께 읽어야 하는 문제는 Opus 9건 중 8건 대 Haiku 4건으로 갈렸고 사실 오기입 사고도 Haiku에서 났다. 다만 조건당 1회 실행이고, 다른 연구들은 모델 크기보다 추출 프롬프트·전용 학습이 더 크게 작용할 수 있음을 보여 결론은 잠정적이다.

### Cited Findings
- `[측정](열람)` woliveiras 실험(Claude Opus 5.5 대 Haiku 5.5, 동일 스키마·프롬프트, 6개 글과 20개 글): 20개 글에서 오류 탐지는 양쪽 9/13. 교차 글 문제는 Opus 8/9, Haiku 4/9. 6개 글에서는 차이 없음(오류 3/5씩, 교차 글 2/2씩). 인용 누락 탐지 Opus 4/4·Haiku 3/4, 참조 형식 Opus 33/41·Haiku 22/41, 추론 공백은 Haiku 21/36·Opus 18/36으로 Haiku가 더 많이 보고. — [verification.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/results/verification.md)
- `[측정](열람)` 저자 요약: "The cheaper model was weakest at comparing sources." 잘못된 서술을 사실로 기록한 것은 Haiku 실행이었다. 발견 사항은 어느 실행의 것인지 모르는 Claude Sonnet 5.5가 재검증했고 독립적인 인간 주석자는 없었다. 조건당 1회 실행. — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f), [README](https://github.com/woliveiras/llm-wiki-experiment)
- `[측정](열람)` 같은 실험의 규칙 위반: 쓰기 범위 위반은 두 모델 모두에서 나왔고, 사용자 설정 폴더에 쓴 것은 Haiku의 17번째 ingest였다. Haiku는 블로그 작성 가이드를 가끔 열어 봤고 Opus는 열지 않았다. — [PROTOCOL.md](https://github.com/woliveiras/llm-wiki-experiment/blob/main/PROTOCOL.md)
- `[측정](발췌)` 크기보다 전용 학습: MemReader (arXiv 2604.07877)의 증류된 0.6B 추출기는 HaluMem-Medium에서 추출 정확도 95.66%로 가장 높았고 GPT-4o-mini 기반 수동 추출 기준선을 여러 설정에서 앞섰다. 재현율과 갱신 정답은 4B 변형이 최고. — [arXiv 2604.07877](https://arxiv.org/abs/2604.07877)
- `[측정](발췌)` DoubtMem (arXiv 2612.06943): 연산 단위 충실성 보상으로 학습한 추출기가 HaluMem-Medium에서 QA 정확도 68.00%, 환각률 11.83%. 해당 학습을 뺀 변형은 환각률 17.97%. — [arXiv 2612.06943](https://arxiv.org/pdf/2612.06943)
- `[의견](발췌)` Aerospike 블로그: 소형 추출 모델을 더 강한 모델로 바꿔도 쓰레기 메모리 비율이 거의 변하지 않았고 원인은 추출 프롬프트였다고 보고(일화, 통제 실험 아님). — [Aerospike 블로그](https://aerospike.com/blog/ai-agent-memory-design/)
- `[측정](발췌)` 회로 분석 논문(arXiv 2605.03354): 소형 에이전트는 내용을 안정적으로 추출·근거화하기 전에 메모리 라우팅·갱신 결정을 먼저 내린다. — [arXiv 2605.03354](https://arxiv.org/html/2605.03354v2)
- `[측정](발췌)` 판독·판정 쪽 모델 강도: 결정적 리졸버 파이프라인에서 gpt-4o-mini 78.0% 대 gpt-4o 94.8%(단일 홉), 30.2% 대 51.5%(다중 홉). Zep 블로그에서는 gpt-4o-mini일 때 지식 갱신이 전체 컨텍스트 기준선보다 낮았다(74.4% 대 76.9%). — [arXiv 2606.01435](https://arxiv.org/pdf/2606.01435), [Zep 블로그](https://blog.getzep.com/state-of-the-art-agent-memory/)
- `[측정](발췌)` 강한 모델이 항상 안전한 것은 아니다: Memory Trust Gap에서 오래된 노트가 최신처럼 보이게 날짜가 찍히면 더 큰 모델이 더 많이 속았다(Qwen3-8B는 평범한 오래된 노트는 무시했지만 새 날짜가 찍힌 노트는 매번 신뢰). 시험 범위는 8B 이하. — [arXiv 2609.01852](https://arxiv.org/abs/2609.01852v1)
- `[제안](열람)` 반대 방향의 실무 관행: frankchu91은 ingest와 lint에 저렴한 로컬 모델을, 종합 질문에만 큰 모델을 쓰고 "The log records which model wrote each page." — [Karpathy gist 댓글](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)

### Inferences
- 유일한 직접 근거는 "단일 소스 요약은 저렴한 모델로도 되지만, 소스 간 대조(기존 위키와 새 소스의 모순 판정)는 강한 모델이 유의미하게 낫다"는 쪽을 가리킨다. 위키 ingest에서 오류가 누적되는 지점이 바로 이 교차 대조이므로, 모델을 아낀다면 ingest가 아니라 구조 lint 쪽에서 아끼는 편이 근거와 맞는다(추론, 표본 1회).
- 페이지마다 작성 모델을 로그에 남기는 관행은 나중에 약한 모델이 쓴 페이지만 골라 재검증·재구축할 수 있게 해 준다(추론).

### Gaps
- ingest 모델 크기별 "잘못 기록된 주장 비율"을 통제해 잰 연구는 찾지 못했다. woliveiras 실험은 모델이 보고한 문제만 세며 위키에 실제로 들어간 오류의 전수 조사가 아니다.
- 같은 실험의 교차 글 집계에는 P077 분할에 따라 Haiku가 4/9 또는 5/9로 달라질 수 있다는 사후 조정 서술이 있어 정확한 값에 약간의 모호함이 있다.
- 요약 환각률의 모델별 차이(예: 공개 환각 리더보드)는 이번에 조사하지 않았다.
