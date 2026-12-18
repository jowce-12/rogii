# a2a_fleet — 중앙 에이전트가 A2A로 LLM 도구를 설치·실행·호출하는 프로토타입

각 PC에 **노드 에이전트**(A2A 서버)를 하나 띄우고, **중앙**(A2A 클라이언트)이 "도구 ID + 파라미터"만 보내면
노드가 다운로드 → 해시 검증 → 설치 → 기동 → 프롬프트 호출까지 처리합니다.
도구 자체는 A2A를 몰라도 됩니다. 노드 에이전트가 어댑터로 감쌉니다.

```
중앙 (fleet.central / fleet.llm_agent)          A2A 클라이언트
        │  JSON-RPC + SSE, Bearer 토큰
        ▼
노드 에이전트 (fleet.node_agent)                 A2A 서버, PC마다 1개
        │  카탈로그(허용 목록) · 설치기 · 프로세스 관리 · 어댑터
        ▼
tool-a.exe (CLI)      tool-b.exe (OpenAI 호환 서버)
```

## 바로 돌려보기

Python 3.10 이상이 필요합니다.

```bash
pip install -r requirements.txt
python demo/run_demo.py     # 저장소 1개 + 노드 2개를 로컬에 띄워 전 과정을 시연하고 정리
python -m pytest -q         # 43개 테스트
```

데모 도구 두 개(`demo/tools/`)는 어느 OS에서나 돌도록 파이썬 스크립트로 만든 대역입니다.
`echo-cli`는 stdin으로 프롬프트를 받는 CLI형, `mini-llm`은 `/v1/chat/completions`를 스트리밍하는 서버형입니다.

## 실제로 쓰는 순서

1. **카탈로그 작성** — 노드가 설치해도 되는 도구 목록. 형식은 아래 참고.
2. **노드 에이전트 실행** (PC마다)
   ```
   python -m fleet.node_agent --catalog catalog.yaml --root C:\fleet --name pc-01 --port 8801
   ```
   최초 실행 시 `<root>/token.txt`에 토큰을 만듭니다. 루프백이 아닌 주소로 열려면
   `--ssl-certfile/--ssl-keyfile`을 주거나, 앞단에서 TLS를 종단한다면 `--allow-plain-http`를 명시해야 합니다.
3. **중앙에서 노드 목록 작성** (`nodes.yaml`)
   ```yaml
   nodes:
     pc-01:
       url: https://pc-01.corp.example:8801
       token_file: tokens/pc-01.txt      # 또는 token_env: FLEET_TOKEN_PC01
   ```
4. **명령**
   ```
   python -m fleet.central --nodes nodes.yaml nodes                       # 에이전트 카드 조회
   python -m fleet.central --nodes nodes.yaml status                      # 전 노드 상태
   python -m fleet.central --nodes nodes.yaml run all mini-llm -p model=mini-1 --yes
   python -m fleet.central --nodes nodes.yaml invoke pc-01 mini-llm "안녕"
   python -m fleet.central --nodes nodes.yaml stop all mini-llm
   python -m fleet.central --nodes nodes.yaml ask "모든 노드에 mini-llm을 띄워줘"
   ```
   `run` = 없으면 설치하고, 서버형이면 기동 후 헬스체크 통과까지 기다립니다. 노드 이름 `all`은 병렬로 전 노드에 보냅니다.

## 카탈로그 형식

```yaml
repo_base: https://repo.corp.example/llm-tools/     # 패키지는 여기서만 받음
tools:
  - id: llama-server                                 # 예시입니다. 값은 실제 배포본에 맞춰 채우세요.
    version: "1.0.0"
    requires_approval: true                          # 설치 전 운영자 승인 요구
    package:
      file: llama-server-1.0.0.zip                   # 경로·URL 불가, 파일 이름만
      sha256: <배포본의 SHA-256 64자>
      signer: "Example Corp"                         # 지정 시 Authenticode 서명 주체 확인(Windows)
    install:
      type: zip                                      # zip | file | msi | inno | nsis | winget
      verify_file: llama-server.exe                  # zip일 때 서명을 확인할 파일
    interface:
      type: openai-http                              # openai-http(서버형) | cli(1회 실행형)
      command: ["{install_dir}/llama-server.exe", "--port", "{port}", "-c", "{ctx}"]
      model: default
      health_path: /health
    params:
      ctx: {type: int, default: 4096, min: 512, max: 32768}
```

- `command`는 **argv 리스트**입니다. 셸을 거치지 않고, 템플릿 한 항목이 인자 하나가 됩니다.
- 요청이 채울 수 있는 값은 `params`에 선언된 것뿐이고, `str` 파라미터는 `pattern`이나 `choices`가 필수입니다.
- `demo/publish.py`가 배포 단계의 예시입니다(패키징하면서 SHA-256을 계산해 카탈로그에 기록).

## A2A를 어떻게 썼나

| A2A 개념 | 여기서의 쓰임 |
|---|---|
| Agent Card (`/.well-known/agent-card.json`) | 노드 주소, 인증 방식(Bearer), 스킬 = 수명주기 동작 8개 + 카탈로그 도구별 1개 |
| Message + DataPart | 요청 본문 `{"action": "ensure", "tool": "...", "params": {...}}` |
| Task + 상태 스트림(SSE) | 설치·기동 진행 상황(`working` 메시지), 실패는 `failed`, 카탈로그 밖 요청은 `rejected` |
| `input-required` | 승인이 필요한 설치는 여기서 멈추고, 같은 Task에 `{"approve": true}`가 와야 진행 |
| Artifact | 결과는 `result`(데이터), 도구 응답은 `output`(텍스트 청크 스트림) |
| CancelTask | 승인 대기 중인 작업 취소. 다운로드 중 취소는 취소 플래그로 중단(설치기 단위로만 테스트) |

## 보안 모델

이 구조는 원격 실행 통로이므로 권한을 노드 쪽 카탈로그에 묶었습니다.

- 중앙(그리고 LLM)은 **도구 ID와 선언된 파라미터만** 보낼 수 있습니다. URL·경로·명령줄은 요청에 넣어도 무시되거나 거부됩니다.
- 패키지는 `repo_base` + 파일 이름으로만 받고(리다이렉트 차단), **SHA-256이 카탈로그와 일치해야** 풀거나 실행합니다.
- zip 내부 경로가 설치 디렉터리를 벗어나면 거부합니다.
- 카드 외 모든 요청은 Bearer 토큰이 필요하고, 평문 HTTP로 외부에 바인딩하는 것은 기본 거부입니다.
- 승인은 **자동화(LLM)가 임의로 설치하는 것**을 막는 장치입니다. 토큰을 가진 중앙이 탈취되면 승인도 대신 보낼 수 있으니, 그 위협은 mTLS/네트워크 분리로 막아야 합니다.

## LLM 계층 (`ask`)

`fleet/llm_agent.py`는 Claude(`claude-opus-5-5`)가 `get_catalog / get_status / ensure_tool / stop_tool / invoke_tool`
다섯 함수를 골라 쓰는 수동 도구 루프입니다. 삭제(uninstall)는 LLM에 주지 않았습니다.
인증은 `ant auth login` 또는 `ANTHROPIC_API_KEY`. 안전 분류기가 요청을 거절하면 서버가 권장 대체 모델로 재시도하도록
`fallbacks="default"`(베타)를 켜 두었습니다.

## 검증 범위

| 항목 | 상태 |
|---|---|
| 설치(zip)·해시 검증·기동·헬스체크·스트리밍 호출·중지·삭제·승인·취소·인증 | Linux에서 실행해 확인 (데모 + 테스트) |
| Windows에서의 동작 전반 (`taskkill` 트리 종료, 경로 처리 등) | **미검증** — 코드는 분기해 두었으나 Windows에서 돌려보지 못함 |
| `msi` / `inno` / `nsis` / `winget` 설치, Authenticode 서명 확인 | **미검증** — 명령줄 구성만 단위 테스트, 실제 실행은 안 해봄 |
| `ask`의 실제 Claude API 호출 | **미검증** — 자격증명이 없어 대역 클라이언트로 루프·도구 실행·승인 경로만 테스트 |

## 아직 없는 것

- MCP(stdio) 서버형·GUI 전용 exe 어댑터, CLI 도구의 토큰 단위 스트리밍(지금은 종료 후 한 번에 반환)
- mTLS, 노드별 권한 분리, 카탈로그 서명 배포(지금은 노드의 로컬 파일을 신뢰)
- 노드가 먼저 밖으로 연결하는 릴레이(지금은 중앙 → 노드 방향 접속이 가능해야 함)
- 노드 에이전트 재시작 시 실행 중이던 도구 인계(종료 시 자신이 띄운 도구를 모두 내림), Task 영속화, 푸시 알림
- `msi`/`inno`/`nsis`/`winget`로 설치한 도구의 삭제
- 노드 에이전트 자체의 최초 배포(A2A 밖의 일: Intune/SCCM/GPO 등)와 Windows 서비스 등록
