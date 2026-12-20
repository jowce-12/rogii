# a2a_fleet — 중앙 A2A 게이트웨이 + PC별 로컬 런타임 프로토타입

중앙 서버에 **게이트웨이**를 두고, 각 PC에는 **로컬 런타임**을 하나씩 둡니다. 사용자의 앱은 자기 PC의 로컬 런타임에만 A2A로 요청하고,
에이전트가 서버에서 돌든 PC에서 돌든 똑같이 씁니다. 서버에서 도는 에이전트도 작업 도중 **그 PC의 정보**(파일·폴더·디스크·화면 등)를
요청할 수 있고, 어디까지 줄지는 PC 쪽이 정합니다.

```
사용자 PC                                                  중앙 서버
 앱 / CLI (fleet.client) / 브라우저 화면 (.exe)             게이트웨이 (fleet.gateway)
   │ A2A (127.0.0.1, 로컬 토큰)                              ├ 서버 실행 에이전트: exe·CLI·stdio·HTTP API·상주 서버
   ▼                                                        │    ├ Claude 에이전트 / pi 에이전트(GLM-5.3 등)
                                                            │    └ 그 에이전트들의 도구: MCP 서버 (DB·Jira 등)
 로컬 런타임 (fleet.local_runtime) ── A2A (사용자 토큰) ──▶  ├ GET /agents, GET /client-catalog
                                                            └ 사용자 인증 · 에이전트별 접근 제한
   ├ PC 기능: system_info, list_roots, disk_usage,
   │          list_dir, read_file, screenshot (정책·폴더 범위·동의·감사 로그)
   ├ PC 실행 에이전트: exe·CLI·stdio(사용자에게 질문)·HTTP API (동의 후 설치)
   └ PC의 MCP 서버: 서버 쪽 Claude·pi의 도구 (설치 동의 + 호출마다 PC 정책)
```

그림으로 본 전체 구조와 요청 순서는 **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**, 에이전트를 붙이는 방법은
**[docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md)**(개발 가이드)에 있습니다.

## 에이전트가 PC 정보를 얻는 세 가지 방식

| 방식 | 동작 | 데모 에이전트 |
|---|---|---|
| ① 첨부 | 사용자가 파일을 요청에 붙여 보냄 | `doc-summarizer` |
| ② 작업 중 요청 | 서버 에이전트가 작업 도중 멈추고 PC에 요청 → 로컬 런타임이 정책대로 응답·거절·사용자 확인 | `pc-doctor`(exe형), `pc-assistant`(Claude) |
| ③ PC에서 실행 | 에이전트를 PC에 설치해 로컬에서 실행 (설치는 항상 사용자 동의 후) | `echo-cli`, `report-builder` |
| ④ PC의 도구 | PC에 설치한 MCP 서버의 도구를 서버 쪽 Claude·pi가 씀 (호출마다 PC 정책) | `pc-notes` ← `notes-assistant` |

그 밖에 PC 정보가 필요 없는 공용 에이전트(`mini-llm`, OpenAI 호환 상주 서버; `faq-http`, 자체 HTTP API)도 같은 방식으로 씁니다.

## PC 쪽 에이전트 — 형태가 정해지지 않아도 붙일 수 있게

에이전트가 어떤 모양이 될지 몰라도 카탈로그 항목 하나로 붙도록, PC 쪽에서 다음 세 가지를 공통으로 지원합니다. 자세한 규칙은 [개발 가이드](docs/AGENT_GUIDE.md)에 있습니다.

| 지원 | 동작 | 데모 |
|---|---|---|
| **stdio 에이전트(PC 실행 포함)** | JSON 줄 프로토콜. 작업 중 `question`으로 **사용자에게 묻고** 답을 받아 이어감. 서버에서 돌면 PC 정보 요청도 가능 | `report-builder`(PC), 테스트용 `asker`(서버) |
| **PC의 MCP 서버** | 서버의 Claude·pi가 대화 시작 때 PC에 도구 목록을 요청(`mcp_tools`) → 설치 안 됐으면 **설치 동의** → 도구 호출(`mcp_call`)마다 PC 정책(`local.yaml`의 `mcp_servers`, 기본 `ask`) | `pc-notes` + `notes-assistant`(Claude) |
| **HTTP 템플릿 어댑터** | 이미 HTTP API가 있는 프로그램·서비스를 코드 없이 연결. 요청 틀(메서드·경로·헤더·쿼리·본문)에 프롬프트와 파라미터를 채우고 응답 경로에서 답을 꺼냄 | `faq-http`(서버), 테스트용 `faq-pc`(PC) |

```yaml
- id: faq-http
  runs_on: server
  package: {file: faq-http-1.0.0.zip, sha256: ...}
  install: {type: zip}
  interface:
    type: http
    command: ["{install_dir}/faq.exe", "--port", "{port}"]     # 또는 url: https://faq.corp.internal
    request: {method: POST, path: /ask, body: {question: "{prompt}", lang: "{lang}"}}
    response: {path: result.answer}
  params:
    lang: {type: str, choices: [en, ko], default: en}
```

## MCP 서버 — Claude 에이전트의 도구로 붙이기

MCP 서버(사내 DB, Jira 등)는 사용자가 직접 부르는 에이전트가 아니라 **`claude`·`pi` 에이전트의 도구**로 붙습니다.
게이트웨이 옆(`runs_on: server`)에도, 사용자 PC(`runs_on: client`, 위의 ④)에도 둘 수 있습니다. 아래는 서버 쪽 예입니다.

사용 시나리오 (`db-helper` 예):

1. 사용자가 로컬 런타임에 자연어로 요청: `ask db-helper "지난주 장애 건 정리하고, 내 디스크가 꽉 찬 것과 관련 있는지 봐줘"`
2. 게이트웨이의 Claude가 `incident-db` MCP 서버의 도구(`search_incidents`, `get_incident`)로 서버 쪽 데이터를 조회 — 사용자에게 묻지 않음
3. 같은 답을 만드는 도중 PC의 로그 파일이 필요하면 PC 기능(`read_file`)을 요청 → PC가 정책대로 처리하고 필요하면 사용자에게 확인
4. 결과가 사용자에게 스트리밍됨

카탈로그 예:
```yaml
- id: incident-db                     # MCP 서버: 패키지로 배포, 게이트웨이 옆에서 stdio로 실행
  runs_on: server
  package: {file: incident-db-1.0.0.zip, sha256: ...}
  install: {type: zip}
  interface: {type: mcp, command: ["{install_dir}/incident-db.exe"], timeout_sec: 30}
  allowed_users: [alice]              # 이 서버의 도구를 쓸 수 있는 사용자 (생략 시 전원)
- id: db-helper                       # 사용자가 부르는 에이전트
  runs_on: server
  install: {type: builtin}
  interface: {type: claude, model: claude-opus-5-5}
  mcp_servers: [incident-db]          # 이 에이전트가 쓰는 MCP 서버들
  client_capabilities: [list_roots, list_dir, read_file]
```

- MCP 서버는 처음 쓸 때 설치·시작되고, **Claude·pi의 모든 대화가 서버 프로세스 하나를 같이 씁니다**(pi는 게이트웨이가 loopback으로 여는 HTTP 프록시로 붙음). 프로세스가 죽으면 다음 호출에서 다시 띄우고, 게이트웨이가 종료되면 함께 내립니다.
- Claude에게는 도구가 `<서버>__<도구>` 이름(예: `incident-db__search_incidents`)과 서버가 공개한 입력 스키마로 보입니다.
- **접근 제한은 MCP 서버 단위로도 적용됩니다.** 사용자가 쓸 수 없는 MCP 서버의 도구는 그 사용자의 세션에 아예 들어가지 않습니다.
- MCP 서버 항목은 `/agents` 목록에 나오지 않고 A2A로 직접 호출할 수도 없습니다(404).
- 데모의 `incident-db`는 MCP Python SDK 2.x(`MCPServer`)로 만든 대역입니다. 도구에서 `ToolError`를 던져야 오류 메시지가 모델에게 전달됩니다.

## pi 에이전트 (GLM-5.3 등)

같은 일을 Claude 대신 [pi](https://pi.dev) 코딩 에이전트와 pi가 지원하는 모델(예: Z.ai의 GLM-5.3)로 할 수 있습니다.
사용자 입장에서는 똑같이 `ask db-helper-glm "..."`이고, MCP 도구와 PC 기능(동의 포함)도 그대로 씁니다.

```yaml
- id: db-helper-glm
  runs_on: server
  install: {type: builtin}
  interface: {type: pi, provider: zai, model: glm-5.3, thinking: medium, timeout_sec: 300}
  mcp_servers: [incident-db]
  client_capabilities: [list_roots, list_dir, read_file]
```

준비 (게이트웨이 서버에서):
- pi 설치: `npm i -g @earendil-works/pi-coding-agent` (Node 20.6+). 다른 위치면 게이트웨이에 `--pi <경로>`.
- 모델 인증: Z.ai는 게이트웨이 프로세스 환경에 `ZAI_API_KEY` (중국 리전은 `ZAI_CODING_CN_API_KEY`, provider `zai-coding-cn`).
- 사내에 GLM을 직접 띄웠다면 `--pi-models models.json`으로 제공자 주소를 바꿉니다:
  ```json
  {"providers": {"zai": {"baseUrl": "https://glm.corp.example/v1", "apiKey": "$GLM_KEY"}}}
  ```
  (테스트도 이 방법으로 `zai` / `glm-5.3` 설정을 그대로 둔 채 주소만 대역 서버로 바꿔 실행합니다.)

동작 방식:
- **대화마다 pi를 RPC 모드(`pi --mode rpc`)로 하나 띄웁니다.** 같은 대화의 후속 요청은 같은 pi 세션에 이어 보내므로 앞의 대화를 기억합니다(아래 "대화").
  대화 전용 설정 폴더(`PI_CODING_AGENT_DIR`)에는 그 사용자가 쓸 수 있는 MCP 서버만 적은 `mcp.json`이 들어가고, 대화가 닫히면 폴더째 지웁니다.
- 카탈로그 MCP 서버는 pi가 따로 띄우지 않고, 게이트웨이가 공유하는 서버에 loopback HTTP 프록시(`McpHttpProxy`)로 붙습니다.
  프록시는 대화마다 발급한 토큰으로 그 사용자에게 허용된 서버만 열어 주고, 대화가 닫히면 토큰을 폐기합니다.
- PC 기능은 `fleet-pc`라는 MCP 서버(`fleet/pi_bridge.py`)로 pi에 들어갑니다. 이 서버의 도구 호출은 loopback 연결과 대화별 비밀 토큰으로 게이트웨이에 돌아오고,
  게이트웨이는 다른 에이전트와 똑같이 PC에 요청합니다(정책·범위·동의·감사).
- **pi의 기본 도구(read·bash·edit·write)는 모델에 선언하지 않습니다**(`--tools 'mcp__*'`). 공유 게이트웨이에서 켜 두면 아무 사용자의 요청으로 게이트웨이에서 셸 명령이 실행될 수 있기 때문입니다.
  확장·스킬·프롬프트 템플릿·AGENTS.md도 읽지 않습니다.
- 시스템 프롬프트는 pi의 기본(코딩 도우미) 대신 카탈로그의 `interface.system` 또는 기본 문구로 바꿉니다.

## 대화 — 같은 사용자의 후속 질문

`claude`·`pi` 에이전트는 같은 사용자의 같은 대화(A2A context)에서 온 요청을 하나의 세션으로 이어 받습니다.

```
python -m fleet.client --token-file ... ask db-helper-glm "지난주 장애 중 가장 큰 건?"
python -m fleet.client --token-file ... ask db-helper-glm "그거 해결됐어?" --continue      # 앞의 답을 기억
python -m fleet.client --token-file ... ask db-helper-glm "..." --context <대화 id>         # 특정 대화로
```

- **사용자 단위로 격리됩니다.** 대화는 (사용자, 에이전트, 대화 id)로 구분하므로 다른 사용자가 같은 대화 id를 보내도 새 대화가 됩니다.
  A2A 작업 저장소도 사용자별로 나뉘어 있습니다.
- 한 대화는 한 번에 요청 하나만 처리합니다. 답하는 중(PC 동의 대기 포함)에 같은 대화로 또 보내면 거절됩니다.
- 대화는 마지막 요청 후 `--conversation-idle`(기본 900초) 동안 쓰이지 않으면 닫힙니다(pi 프로세스 종료, 기록 삭제).
  사용자당 열어 둘 수 있는 대화는 `--conversations-per-user`(기본 4)개이며, 넘치면 가장 오래 쉬고 있는 대화부터 닫습니다.
- 실패하거나 취소된 요청은 그 대화를 닫습니다. 다음 요청은 새 대화로 시작합니다.
- 대화 기록에는 PC에서 동의를 받아 넘긴 내용도 남습니다. 대화가 열려 있는 동안 게이트웨이 메모리(pi는 대화 폴더)에 있고, 닫히면 지워집니다.
- 대화를 이어 가면 매 호출에 앞의 대화가 함께 가므로, 호출당 토큰은 대화가 길어질수록 늘어납니다. pi는 맥락 한도에 가까워지면 앞부분을 자동 요약합니다.

## 바로 돌려보기

Python 3.11 이상이 필요합니다.

```bash
pip install -r requirements.txt
python demo/run_demo.py                 # 패키지 저장소 + 게이트웨이 + alice PC의 로컬 런타임을 띄워 시연하고 정리
python demo/run_demo.py --with-claude   # Claude 에이전트(db-helper의 MCP 사용 포함)까지 — 게이트웨이에 Claude 자격증명 필요
python demo/run_demo.py --with-glm      # pi + GLM-5.3 에이전트까지 — pi 설치와 ZAI_API_KEY 필요
python -m pytest -q                     # 138개 테스트 (pi가 없으면 pi를 실행하는 9개, Node Playwright가 없으면 브라우저 테스트 2개를 건너뜀)
```

데모 에이전트(`demo/agents/`)는 어느 OS에서나 돌도록 파이썬 스크립트로 만든 대역입니다. 실제로는 그 자리에 `.exe`를 둡니다.
패키지된 `a2a-fleet-local.exe`는 이런 파이썬 대역도 exe 안의 파이썬으로 실행하므로(`--run-python`), PC에 파이썬이 없어도 데모가 돕니다.

## 실제로 쓰는 순서

1. **카탈로그** (`catalog.yaml`, 게이트웨이에 둠) — 에이전트마다 어디서 돌지(`runs_on`), 형태, 패키지와 SHA-256, PC에 요청할 수 있는 기능.
   `demo/catalog.src.yaml`이 예시이고, `demo/publish.py`가 패키징하면서 해시를 채웁니다.
2. **사용자 목록** (`users.yaml`) — 토큰 자체가 아니라 SHA-256만 저장합니다.
   ```yaml
   users:
     alice: {token_sha256: <토큰의 sha256 64자>}
   ```
3. **게이트웨이**
   ```
   python -m fleet.gateway --catalog catalog.yaml --users users.yaml --root D:\gateway ^
       --host 0.0.0.0 --port 8700 --ssl-certfile cert.pem --ssl-keyfile key.pem --public-url https://gw.corp:8700
   ```
4. **로컬 런타임** (PC마다, 사용자 로그인 세션에서) — 설정 예:
   ```yaml
   gateway: https://gw.corp:8700
   gateway_token_file: alice.token        # 이 파일 기준 상대 경로
   # gateway_ca: corp-ca.pem              # 사내 CA를 쓸 때
   port: 8800
   allowed_paths: ['C:\Users\alice\Downloads', 'D:\work']   # 에이전트가 볼 수 있는 폴더
   capabilities:                          # allow | ask | deny (기본값은 fleet/protocol.py)
     read_file: ask
     screenshot: deny
   mcp_servers:                           # PC MCP 서버별 도구 호출 규칙 (기본 ask = 호출마다 확인)
     pc-notes: allow
   ```
   ```
   python -m fleet.local_runtime --config local.yaml --root C:\Users\alice\.fleet
   ```
   항상 `127.0.0.1`에만 열리고, `<root>\local-token.txt`의 로컬 토큰이 있어야 쓸 수 있습니다.
5. **사용**
   ```
   python -m fleet.client --token-file C:\Users\alice\.fleet\local-token.txt agents
   python -m fleet.client --token-file ... ask pc-doctor "디스크가 왜 꽉 찼어?"
   python -m fleet.client --token-file ... ask doc-summarizer "요약해줘" --file report.txt
   python -m fleet.client --token-file ... ask db-helper "그중 제일 심각한 건?" --continue
   python -m fleet.client --token-file ... ask report-builder "A팀" --answer "12월 셋째 주"
   ```
   동의가 필요한 순간에는 `? ... allow? [y/N]`로 묻습니다. `--yes`/`--no`로 미리 답할 수도 있습니다.
   에이전트가 직접 묻는 질문에는 터미널에서 답하거나 `--answer`로 미리 줍니다(질문마다 하나씩, 순서대로).

## 브라우저 화면과 `.exe` (사용자용)

사용자는 명령줄 대신 PC에서 **`a2a-fleet-local.exe`를 실행**하면 됩니다. 로컬 런타임이 뜨고 브라우저에 화면이 열리며, 이미 떠 있으면 화면만 다시 엽니다.

- **화면 구성**: 왼쪽에 이 PC에서 쓸 수 있는 에이전트 목록(서버/이 PC, 쓰는 MCP 서버, 요청할 수 있는 PC 정보), 오른쪽에 대화가 있습니다.
- **동의 카드**: 에이전트가 PC 정보를 요청하거나, PC에 설치가 필요하거나, PC의 도구(MCP)를 실행하려 하면 대화 중간에 카드가 뜹니다. 경로·크기·도구 인자 같은 내용을 보고 허용·거부를 누릅니다.
- **질문 카드**: 에이전트가 작업 중에 물으면 입력 칸이 있는 카드가 뜨고, 답하면 이어서 진행합니다.
- **그 밖의 기능**: 파일 첨부(①), 새 대화(기본은 이어서 묻기), 로컬 런타임 종료 버튼이 있습니다.
- **설정 파일 위치**: `local.yaml`(예시는 `packaging/local.example.yaml`)은 `.exe` 옆이나 `%APPDATA%\a2a-fleet\local.yaml`에 둡니다.
  설치된 에이전트, 감사 로그, 토큰, 로그는 `%LOCALAPPDATA%\a2a-fleet`에 쌓입니다.
- **명령줄로 열기**: 같은 일을 `python -m fleet.launcher --config local.yaml`로 할 수 있고, 이미 떠 있는 런타임의 화면은 `python -m fleet.client --token-file ... ui`로 엽니다.

화면의 보안(`fleet/web_ui.py`). `127.0.0.1`이어도 사용자가 연 다른 웹 페이지가 이 주소로 요청을 보낼 수 있으므로 다음을 지킵니다.
- 로그인은 로컬 토큰을 가진 쪽(런처, CLI)만 발급하는 **일회용·1분짜리 링크**로만 됩니다. 세션 쿠키는 HttpOnly, SameSite=Strict입니다.
- 모든 요청은 Host 헤더가 이 런타임 주소여야 합니다(DNS 리바인딩 차단).
- 상태를 바꾸는 요청은 Origin이 이 주소여야 하고 `X-Fleet-UI` 헤더와 JSON 본문이 있어야 합니다(다른 사이트의 폼·스크립트 차단).
- CSP로 외부 스크립트와 프레임 삽입(클릭재킹)을 막고, 에이전트 출력은 HTML이 아니라 텍스트로만 넣습니다.
- 화면을 닫으면 그 화면이 답하지 못한 동의 질문은 거부로 처리됩니다.

`.exe` 만들기 (Windows에서, `a2a_fleet` 폴더에서):
```
powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
```
결과는 `dist\a2a-fleet-local.exe`(단일 파일, PC MCP 서버용 `mcp` 포함, 게이트웨이용 `anthropic` 제외)와 `dist\local.yaml`입니다. PyInstaller는 크로스 빌드를 하지 않으므로 Windows용은 Windows에서 빌드해야 합니다.
사내 배포라면 코드 서명을 권합니다(서명 없는 실행 파일은 SmartScreen이나 백신이 막을 수 있음). Linux·macOS는 `bash packaging/build_exe.sh`입니다.

## 에이전트 형태 (catalog `interface.type`)

| 형태 | 동작 | 실행 위치 |
|---|---|---|
| `cli` | 요청마다 프로세스 실행, 프롬프트는 stdin 또는 인자, stdout이 답 | 서버·PC |
| `openai-http` | 상주 서버를 띄워 두고 `/v1/chat/completions`로 중계 | 서버·PC |
| `http` | 요청 틀로 아무 HTTP API나 호출 (`url`로 기존 서버, 또는 `command`로 직접 띄움) | 서버·PC(PC는 자기 자신만) |
| `stdio-agent` | 요청마다 프로세스 실행, JSON 줄 프로토콜로 **사용자에게 질문**, 서버에서는 **작업 중 PC 정보 요청**도 가능 | 서버·PC |
| `claude` | 게이트웨이 내장. Claude(`claude-opus-5-5`)가 MCP 서버 도구와 선언된 PC 기능을 도구로 씀 | 서버 |
| `pi` | 게이트웨이 내장. pi 코딩 에이전트 + 카탈로그가 정한 모델(GLM-5.3 등), 도구는 `claude`와 같음 | 서버 |
| `mcp` | MCP 서버(stdio). 직접 호출하는 에이전트가 아니라 `claude`·`pi` 에이전트의 도구 공급원 | 서버·PC |

형태별 입출력 규칙과 예시는 [개발 가이드](docs/AGENT_GUIDE.md)에 있습니다.

## A2A를 어떻게 썼나

| A2A 요소 | 쓰임 |
|---|---|
| Agent Card | 에이전트마다 하나. 게이트웨이 `/agents/<id>/`, 로컬 런타임도 같은 경로로 미러링 |
| Message (텍스트 + 파일 + 데이터) | 요청 본문, 첨부(①), 파라미터 |
| Task 상태 스트림 (SSE) | 진행 상황, 결과 텍스트 청크 |
| `input-required` | ② 서버 에이전트의 PC 정보 요청, PC 쪽 사용자 동의, ③ 설치 동의, ④ PC 도구 목록·호출 요청, 에이전트의 질문 |
| 확장(extension), `required: true` | PC 정보를 요청하는 에이전트는 확장 `urn:a2a-fleet:client-capabilities:v1`을 필수로 선언 → 로컬 런타임을 거치지 않은 호출은 SDK가 거절 |

PC 정보 요청은 PC가 먼저 연 연결 위로 오므로 **PC에 들어오는 연결이 필요 없습니다**(방화벽·NAT 뒤에서도 동작).
요청·응답 형식은 `fleet/protocol.py` 주석에 있습니다. 이 확장은 A2A 표준이 아니라 이 프로토타입의 자체 규약입니다.

## 보안 모델

- **PC 정보 공개는 PC가 결정합니다.** 게이트웨이(그리고 그 위의 LLM)가 무엇을 요청하든 로컬 런타임이 다시 확인합니다.
  - 알 수 없는 기능이나 그 에이전트가 카탈로그에 선언하지 않은 기능은 거절합니다(게이트웨이와 PC가 각각 확인).
  - PC 정책에서 꺼진 기능(`deny`)은 거절합니다.
  - `allowed_paths` 밖의 경로는 거절합니다. `..`와 심볼릭 링크는 경로를 풀어서 확인합니다.
  - `ask` 기능은 사용자에게 묻고, 범위 밖 요청은 묻기 전에 거절합니다.
- **PC 설치는 항상 사용자 동의가 필요합니다.** 카탈로그는 게이트웨이에서 오므로 카탈로그 설정과 무관하게 로컬 런타임이 강제합니다.
  패키지는 SHA-256이 맞아야 풀거나 실행합니다. PC의 MCP 서버도 같습니다: 설치는 도구 목록 요청 때 사용자가 허락한 경우에만 하고,
  설치되지 않은 서버로 온 도구 호출은 묻지도 않고 거절합니다.
- **PC의 MCP 도구 호출은 PC 정책을 따릅니다.** 그 에이전트가 카탈로그에 선언했고 그 사용자가 쓸 수 있는 서버만(게이트웨이와 PC가 각각 확인),
  `local.yaml`의 `mcp_servers` 규칙대로(기본 `ask`: 호출마다 도구 이름과 인자를 보여 주고 확인) 실행합니다.
- **모든 결정은 PC의 감사 로그에 남습니다** (`<root>/audit.jsonl`): 무엇을, 누가 요청했고, 허용·승인·거절 여부와 보낸 바이트 수.
- **인증**: 게이트웨이는 사용자별 토큰(파일에는 해시만), 에이전트별 `allowed_users`. 로컬 런타임은 loopback 전용 + 로컬 토큰.
  게이트웨이를 평문 HTTP로 외부에 여는 것은 기본 거부입니다.
- **대기 시간 제한**: PC 응답을 기다리는 서버 에이전트는 `--park-timeout`(기본 300초) 후 종료되고 작업 파일도 지워집니다.
  PC 쪽 취소는 서버 쪽 작업까지 취소하고, 게이트웨이 종료 시 대기 중인 에이전트도 모두 내립니다.
- **①②는 데이터가 PC 밖으로 나갑니다.** 이것이 문제인 에이전트는 ③(PC 실행)으로 돌리세요.

## 검증 범위

| 항목 | 상태 |
|---|---|
| ①②③ 전 흐름, 정책·범위·동의·감사, 우회 호출 거절, 접근 제한, 대기 시간 제한, 취소, 종료 정리 | Linux에서 실행해 확인 (데모 + 테스트) |
| PC 쪽 공통 지원: PC·서버 stdio 에이전트의 질문(답함·안 답함·빈 답), PC MCP 서버(설치 동의·거절, 호출 허용·거절, 정책 `deny`·`allow`, 미설치 서버 호출 거절, 선언 확인 ×2, 카드·목록 표시), HTTP 템플릿(서버·PC, 파라미터·첨부 거절, 응답 경로, 환경 변수 헤더, 오류) | 테스트로 확인. PC MCP는 Claude(대역)·실제 pi 모두 |
| 대화: 후속 질문이 앞의 대화를 기억(Claude·pi), 다른 사용자는 이어 쓸 수 없음, 한 번에 하나, 사용자당 상한, 유휴 종료, 실패 시 종료 | 테스트로 확인 (pi는 실제 pi 프로세스 재사용까지) |
| MCP 공유: pi 대화 두 개가 게이트웨이의 MCP 서버 프로세스 하나를 같이 씀, 프록시 토큰(없음·위조·허용 밖 서버·폐기 후) 거절 | 실제 pi로 테스트 |
| 브라우저 화면: 일회용 로그인, 다른 Host·Origin·헤더 없는 요청 차단, 보안 헤더, 동의 카드(허용·거부·설치·PC 도구 실행), 질문 카드, 첨부, 대화 이어가기, 화면 닫힘 시 거부 처리, 종료 | HTTP 테스트 + 실제 Chromium으로 화면 조작 |
| 패키지: 같은 spec으로 만든 **Linux** 단일 실행 파일(30MB)을 실제 게이트웨이에 붙여 화면 흐름, 두 번째 실행 시 기존 런타임 열기, 화면에서 종료까지 확인. PC 실행 파이썬 에이전트(`echo-cli`, `report-builder` 질문 포함)와 PC MCP 서버(`pc-notes`)를 exe 안의 파이썬으로 실행, exe 종료 시 MCP 서버도 종료 | 실행해 확인 |
| **Windows `.exe` 빌드와 실행** | **미검증** — 빌드 스크립트만 작성, Windows에서 돌려보지 못함 |
| pi 에이전트: 실제 pi 1.10.0을 RPC 모드로 띄워 `zai`/`glm-5.3` 설정으로 MCP 도구 + PC 기능(승인·거절), 사용자별 MCP 제한, pi 기본 도구 비노출, 오류 보고, 실행 후 정리 | 테스트로 확인 (모델 응답만 OpenAI 호환 대역) — **실제 GLM-5.3 호출은 미검증** |
| MCP: 실제 MCP 서버(SDK 2.4) 시작·도구 목록·호출·오류 전달, PC 기능과 한 답변 안에서 함께 사용, 크래시 후 재시작, 종료 정리 | 테스트로 확인 (모델만 대역) |
| 각 보호 장치(선언 확인 ×2, 범위, 정책 거부, 설치 동의, 필수 확장, 대기 만료, MCP 접근 제한, MCP 직접 호출 차단, 죽은 MCP 연결 폐기, pi 도구 제한, pi 브리지 토큰, pi의 사용자별 MCP 제한, 대화의 사용자 구분, 동시 요청 거절, 실패 시 대화 종료, 사용자당 대화 상한, 프록시 서버별 허용, 대화 종료 시 토큰 폐기, 화면의 Host·Origin·헤더 검사, 일회용 링크, 링크 발급 인증, 화면 닫힘 시 거부, 프레임 금지, PC MCP의 선언 확인 ×2·정책 거부·설치 동의·호출 확인·미설치 서버 호출 거절·호출로는 설치 불가, 답 없는 질문의 작업 취소·프로세스 정리, PC 클라이언트 URL은 PC 자신만, 프롬프트는 템플릿으로 해석 안 됨, PC 일회성 에이전트 첨부 거절, pi 브리지의 PC 도구) | 하나씩 제거한 사본에서 해당 테스트가 실패함을 확인 |
| `claude` 에이전트(`db-helper`, `pc-assistant`, `notes-assistant`)의 루프 | 대역 클라이언트로만 확인 — **실제 Claude API 호출은 미검증** |
| Windows 전반 (경로, 프로세스 트리 종료, cp949 파이프, npm이 만드는 `pi.cmd` 실행 등) | **미검증** — 코드는 분기해 두었으나 Windows에서 실행하지 못함 |
| `screenshot` (PowerShell), `msi`/`inno`/`nsis`/`winget` 설치, Authenticode 확인 | **미검증** — Windows 전용 코드, 실행해보지 못함 |

## 운영 시 유의점

- **로컬 런타임은 Windows 서비스가 아니라 사용자 세션에서 실행하세요**(로그온 작업이나 트레이 앱). 서비스(세션 0)에서는
  사용자의 화면을 캡처할 수 없고, 사용자 프로필 폴더의 권한도 달라집니다.
- PC가 새 에이전트를 받아오려면 로컬 런타임이 게이트웨이 목록을 다시 읽어야 합니다. 처음 보는 에이전트를 요청하거나 목록을 조회할 때
  자동으로 갱신합니다(최소 5초 간격).

## 아직 없는 것

- MCP 도구를 사용자가 구조화된 호출로 직접 쓰는 방식 (지금은 `claude` 에이전트를 통해서만 씀)
- 원격(HTTP) MCP 서버와 그 인증 (PC·서버의 stdio MCP 서버만 지원)
- PC에서 도는 LLM 에이전트(`claude`·`pi`)와, PC 에이전트가 다른 에이전트를 부르는 연쇄 호출
- 사내 SSO(OIDC) 연동 — 지금은 게이트웨이가 발급한 토큰
- 작업 저장소·대화 영속화(지금은 메모리라 게이트웨이·로컬 런타임이 재시작되면 대화가 끊김), 게이트웨이 다중 인스턴스
- 같은 사용자의 서로 다른 대화·에이전트 사이의 정보 공유(예: 사용자별 메모 저장소)
- 장치 조회 같은 추가 PC 기능 — `fleet/protocol.py`에 명세 하나, `fleet/capabilities.py`에 함수 하나를 추가하면 됨
- 카탈로그 서명 배포, 로컬 런타임의 설치 프로그램(MSI)·로그온 시 자동 시작·트레이 아이콘·자동 업데이트, `.exe` 코드 서명
