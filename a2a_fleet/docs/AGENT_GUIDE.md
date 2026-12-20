# 에이전트 개발 가이드

이 문서는 a2a_fleet에 에이전트를 붙이는 사람을 위한 안내입니다. 에이전트 프로그램은 A2A를 몰라도 됩니다.
게이트웨이와 로컬 런타임이 A2A·인증·동의·감사를 맡고, 에이전트는 아래 형태 중 하나로 입출력만 맞추면 됩니다.
카탈로그 항목 하나만 추가하면 서버에서든 사용자 PC에서든 똑같이 쓸 수 있습니다.

전체 구조는 [ARCHITECTURE.md](ARCHITECTURE.md)의 그림을 보세요.

## 1. 형태 고르기

| 지금 가진 것 / 만들 것 | 형태 (`interface.type`) | 서버 | PC |
|---|---|---|---|
| 한 번 묻고 답하는 CLI·`.exe` | `cli` | ○ | ○ |
| 작업 중 **사용자에게 묻거나**, 서버에서 돌며 **PC 정보를 요청**하는 프로그램 | `stdio-agent` | ○ | ○ (PC 정보 요청은 서버에서만) |
| 이미 **HTTP API**가 있는 서비스나 프로그램 | `http` | ○ | ○ |
| OpenAI 호환 채팅 서버 (로컬 LLM 등) | `openai-http` | ○ | ○ |
| **도구 모음** (조회·조작 기능 여러 개) | `mcp` 서버 + 그 도구를 쓰는 `claude`/`pi` 에이전트 | ○ | ○ |
| LLM이 도구를 골라 쓰는 에이전트 (코드 없이 카탈로그만) | `claude` 또는 `pi` | ○ | — |

어디서 돌릴지(`runs_on`)는 이렇게 정합니다.
- **`server`**: 누구나 같은 결과를 받는 일, 서버 쪽 데이터·자원(사내 DB, GPU)이 필요한 일. PC 정보가 조금 필요하면 작업 중에 요청합니다(사용자 PC가 정책대로 허용·거절·확인).
- **`client`(PC)**: PC의 데이터가 PC 밖으로 나가면 안 되는 일, PC에 있는 프로그램·장치를 직접 써야 하는 일. 처음 쓸 때 사용자 동의를 받고 설치됩니다.

## 2. 카탈로그 항목 (공통)

게이트웨이의 `catalog.yaml`에 항목을 추가합니다. 예시는 [`demo/catalog.src.yaml`](../demo/catalog.src.yaml)에 있습니다.

```yaml
- id: report-builder            # 소문자·숫자·._- (64자까지). 사용자가 부르는 이름
  version: 1.0.0                # 바꾸면 PC·서버가 새 버전을 다시 설치함
  description: 주간 보고서 초안을 만듭니다.    # 에이전트 목록과 화면에 보임
  runs_on: client               # server | client
  package: {file: report-builder-1.0.0.zip, sha256: <64자>}   # 패키지 저장소(repo_base)의 파일과 해시
  install: {type: zip}          # zip | file | msi | inno | nsis | winget | builtin
  interface:
    type: stdio-agent
    command: ["{install_dir}/report-builder.exe", "--lang", "{lang}"]
    timeout_sec: 60
  params:                       # 요청마다 바꿀 수 있는 값 (선택)
    lang: {type: str, choices: [ko, en], default: ko}
  allowed_users: [alice, bob]   # 생략하면 모든 사용자
```

- **명령줄**: `command`의 항목 하나가 인자 하나입니다. 셸을 거치지 않으므로 따옴표·`&`·`|` 같은 것이 해석되지 않습니다.
  쓸 수 있는 자리표시자는 `{install_dir}`(설치 폴더), `{port}`(상주 서버의 빈 포트), `{python}`(파이썬 스크립트 에이전트용), 그리고 `params`에 선언한 이름입니다.
  `{python}`은 게이트웨이·로컬 런타임을 돌리는 파이썬이고, 패키지된 `a2a-fleet-local.exe`에서는 exe 안의 파이썬입니다(PC에 파이썬 설치 불필요).
- **파라미터**: `str`(반드시 `pattern` 또는 `choices`), `int`·`float`(`min`·`max`), `bool`. 선언하지 않은 값이나 범위 밖 값은 요청 단계에서 거절됩니다.
  상주 서버(`openai-http`, 명령이 있는 `http`)의 명령줄에는 기본값만 들어갑니다.
- **패키지**: 실행 파일과 부속 파일을 zip으로 묶고 SHA-256을 카탈로그에 적습니다. 해시가 다르면 풀지도 실행하지도 않습니다.
  [`demo/publish.py`](../demo/publish.py)가 묶으면서 해시를 채우는 예입니다. `msi`·`inno`·`nsis`·`winget`은 아직 Windows에서 검증하지 못했습니다.
- **`builtin`**: 설치할 것이 없는 항목(`claude`, `pi`, 그리고 `url`로 외부 서버를 부르는 `http`)에만 씁니다.

## 3. `cli` — 한 번 묻고 답하기

```yaml
interface:
  type: cli
  command: ["{install_dir}/summarize.exe", "--max={max_words}"]
  prompt_via: stdin             # stdin | arg ({prompt}를 command에 넣을 때)
  timeout_sec: 30
```
프롬프트를 stdin(UTF-8)으로 받고, stdout 전체가 답입니다. 종료 코드가 0이 아니면 실패로 보고되고 stderr 끝부분이 오류 메시지가 됩니다.
`prompt_via: arg`이면 `{prompt}`는 그 자체로 한 인자여야 하고 8000자까지입니다. 첨부 파일은 받지 않습니다(필요하면 `stdio-agent`).

## 4. `stdio-agent` — 작업 중 묻고, PC 정보를 요청하기

요청마다 프로세스가 하나 뜨고, stdin/stdout으로 **JSON 한 줄씩** 주고받습니다. 줄마다 JSON 객체 하나이고 끝에 줄바꿈과 flush가 필요합니다.
stdout에 JSON이 아닌 줄을 쓰면 그대로 답의 일부가 되고, stderr는 로그 파일로 갑니다.
Windows 파이프는 UTF-8이 아닐 수 있으므로 **ASCII로만 쓰세요**(Python `json.dumps` 기본값처럼 한글을 `\uXXXX`로).

**호스트 → 에이전트**

| 메시지 | 언제 |
|---|---|
| `{"type":"start","prompt":"...","params":{...},"files":[{"name","path","media_type"}],"capabilities":[...],"work_dir":"..."}` | 시작할 때 한 번. `files`는 첨부 파일이 저장된 경로, `capabilities`는 요청할 수 있는 PC 기능 |
| `{"type":"answer","id":"q1","text":"..."}` | `question`에 대한 사람의 답. 답이 없으면 `"text": null` |
| `{"type":"capability_result","id":"r1","ok":true,"result":{...},"files":[...]}` | `capability_request`의 결과. 거절·실패면 `"ok":false,"error":"..."` |

**에이전트 → 호스트**

| 메시지 | 뜻 |
|---|---|
| `{"type":"output","text":"..."}` | 답의 일부. 바로 사용자에게 스트리밍됨 |
| `{"type":"progress","text":"..."}` | 진행 상황 한 줄 |
| `{"type":"question","id":"q1","text":"어느 기간 보고서인가요?"}` | 사람에게 묻고 `answer`를 기다림 (서버·PC 어디서든) |
| `{"type":"capability_request","id":"r1","capability":"read_file","args":{...}}` | PC 정보 요청. **서버 에이전트만**, 카탈로그 `client_capabilities`에 선언한 것만 |
| `{"type":"done"}` / `{"type":"error","message":"..."}` | 끝. 종료 코드 0으로 끝나도 `done`으로 봄 |

- 요청 하나를 보낸 뒤에는 그 답(`answer`/`capability_result`)을 받을 때까지 다음 요청을 보내지 마세요.
- `timeout_sec`은 에이전트가 **아무것도 보내지 않는 시간**의 한도입니다. 사람의 답을 기다리는 동안은 세지 않습니다.
  대신 서버 에이전트는 게이트웨이의 `--park-timeout`(기본 300초), PC 에이전트는 1시간 안에 답이 와야 하고, 사용자가 답하지 않고 화면을 떠나면 작업이 취소됩니다.
- PC에서 도는 에이전트는 PC를 직접 읽으면 되므로 `capability_request`에는 항상 오류가 돌아갑니다.
- PC 기능 목록과 인자는 [`fleet/protocol.py`](../fleet/protocol.py)의 `CAPABILITIES`에 있습니다: `system_info`, `list_roots`, `disk_usage`, `list_dir`, `read_file`, `screenshot`.

최소 예 (Python, 다른 언어도 같은 규칙):
```python
import json, sys

def send(message):
    sys.stdout.write(json.dumps(message) + '\n'); sys.stdout.flush()

def receive():
    return json.loads(sys.stdin.readline())

start = receive()
send({'type': 'question', 'id': 'q1', 'text': '어느 기간 보고서인가요?'})
period = receive().get('text') or '이번 주'
send({'type': 'output', 'text': f'{start["prompt"]} — {period} 보고서\n'})
send({'type': 'done'})
```
실제 예: [`report-builder`](../demo/agents/report-builder/report_builder.py)(PC에서 질문), [`pc-doctor`](../demo/agents/pc-doctor/pc_doctor.py)(서버에서 PC 정보 요청).

## 5. `http` — 이미 HTTP API가 있을 때

어댑터 코드 없이 **요청 틀**만 적습니다. 게이트웨이(또는 PC)가 틀을 채워 보내고, 응답에서 답을 꺼냅니다.

```yaml
interface:
  type: http
  # 둘 중 하나: 이미 떠 있는 서버의 주소, 또는 직접 띄울 명령 ({port} 필수)
  url: https://kb.corp.internal:8443          # scheme://host[:port], 경로 없이
  # command: ["{install_dir}/faq.exe", "--port", "{port}"]
  request:
    method: POST                                # GET | POST | PUT
    path: /v1/answer                            # 고정 경로
    headers: {Authorization: "Bearer ${KB_API_TOKEN}"}   # 값은 ${환경변수}만, {자리표시자} 불가
    query: {lang: "{lang}"}
    body: {input: {text: "{prompt}", top_k: "{top_k}"}, mode: short}
  response: {path: output.0.text}               # 생략하면 응답 본문 전체가 답
  timeout_sec: 30
  # 명령으로 띄우는 경우: health_path (기본 /health, 200이면 준비됨), startup_timeout_sec (기본 30)
```
- **틀 채우기**: 값 전체가 자리표시자 하나(`"{top_k}"`)이면 그 값의 타입(숫자·참거짓)이 유지되고, 문장 안의 자리표시자는 글자로 바뀝니다.
  결과는 JSON으로 보내므로 프롬프트에 따옴표나 `{}`가 있어도 요청 모양이 바뀌지 않습니다. `{prompt}`는 꼭 어딘가에 있어야 합니다.
- **답**: `response.path`가 가리키는 값이 문자열이면 그대로, 객체·배열이면 JSON 문자열로 돌려줍니다. HTTP 400 이상이면 실패로 보고됩니다.
- **비밀값**: 헤더의 `${이름}`은 호스트(게이트웨이 또는 PC)의 환경 변수에서 채웁니다. 카탈로그에 토큰을 적지 마세요.
- **PC에서** 쓰는 `url`은 PC 자신(`127.0.0.1`, `localhost`)만 가리킬 수 있습니다. 다른 곳을 부를 일이라면 서버 에이전트로 두세요.
- 실제 예: [`faq-http`](../demo/agents/faq-http/faq_service.py).

## 6. `openai-http` — OpenAI 호환 채팅 서버

```yaml
interface:
  type: openai-http
  command: ["{install_dir}/llm-server.exe", "--port", "{port}", "--model", "{model}"]
  model: "{model}"
  chat_path: /v1/chat/completions   # 기본값
  health_path: /health              # 기본값
```
처음 요청 때 서버를 띄워 두고 모든 요청이 같이 씁니다. 스트리밍 응답(`stream: true`)을 그대로 전달합니다. 예: [`mini-llm`](../demo/agents/mini-llm/mini_llm_server.py).

## 7. `mcp` — 도구 모음 (서버 또는 PC)

MCP 서버(stdio)는 사용자가 직접 부르는 에이전트가 아니라 **`claude`·`pi` 에이전트의 도구 공급원**입니다.
도구를 쓸 에이전트의 `mcp_servers`에 이름을 적습니다.

```yaml
- id: pc-notes                  # MCP 서버
  runs_on: client               # server: 게이트웨이 옆에서 / client: 사용자 PC에서
  package: {file: pc-notes-1.0.0.zip, sha256: ...}
  install: {type: zip}
  interface: {type: mcp, command: ["{install_dir}/pc-notes.exe"], timeout_sec: 30}
- id: notes-assistant           # 그 도구를 쓰는 에이전트
  runs_on: server
  install: {type: builtin}
  interface: {type: claude}
  mcp_servers: [pc-notes]
```

| | 서버 MCP (`runs_on: server`) | PC MCP (`runs_on: client`) |
|---|---|---|
| 어디서 도나 | 게이트웨이 옆. 모든 대화가 프로세스 하나를 같이 씀 | 각 사용자 PC. 그 PC의 모든 대화가 같이 씀 |
| 설치 | 처음 쓸 때 자동 | **처음 쓸 때 사용자 동의 후** (거절하면 그 대화에는 도구가 없음) |
| 도구 호출 | 바로 실행 | **PC 정책대로**: `local.yaml`의 `mcp_servers` (기본 `ask` = 호출마다 사용자 확인) |
| 감사 | — | PC의 `audit.jsonl`에 서버·도구·인자·결정이 남음 |
| 접근 제한 | `allowed_users` | `allowed_users` + PC 정책 + 에이전트 선언(게이트웨이와 PC가 각각 확인) |

- 모델에게 보이는 도구 이름: Claude는 `<서버>__<도구>`(예: `pc-notes__add_note`), pi는 `mcp__<서버>__<도구>`이고 PC 도구는 `mcp__fleet_pc__<서버>__<도구>`(pi가 `-`를 `_`로 바꿈).
- 도구 설명과 입력 스키마가 모델이 도구를 고르는 유일한 근거입니다. 무엇을 하고 언제 쓰는지 구체적으로 쓰세요.
- 오류는 MCP 오류로 돌려주세요. Python SDK 2.x(`MCPServer`)에서는 `ToolError`를 던져야 메시지가 모델에게 전달됩니다.
- PC MCP 서버의 데이터는 버전 폴더 밖에 두세요(업데이트 때 버전 폴더가 바뀜). 데모는 `{install_dir}/../data`를 씁니다.
- 실제 예: [`incident-db`](../demo/agents/incident-db/incident_db.py)(서버), [`pc-notes`](../demo/agents/pc-notes/pc_notes.py)(PC).

## 8. `claude` / `pi` — 카탈로그만으로 만드는 LLM 에이전트

```yaml
- id: db-helper
  runs_on: server
  install: {type: builtin}
  interface:
    type: claude                  # 또는 pi
    model: claude-opus-5-5        # pi: provider: zai, model: glm-5.3 (thinking: off|minimal|...|max 선택)
    system: "사내 IT 장애 기록으로 답하세요."   # 생략하면 기본 지시문
    timeout_sec: 300
  mcp_servers: [incident-db, pc-notes]          # 서버·PC MCP 섞어 쓸 수 있음
  client_capabilities: [list_roots, list_dir, read_file]   # PC 기능
```
- 자격 증명은 게이트웨이에만 둡니다: Claude는 `ant auth login` 또는 `ANTHROPIC_API_KEY`, pi(GLM)는 `ZAI_API_KEY` 또는 `--pi-models`로 사내 엔드포인트. 사용자는 아무 키도 등록하지 않습니다.
- 같은 사용자가 같은 대화에서 이어 물으면 앞의 내용을 기억합니다(기본 15분 유휴 시 종료, 사용자당 4개).
- pi의 자체 도구(셸·파일 편집)는 꺼져 있습니다. 쓸 수 있는 것은 위에 선언한 MCP 도구와 PC 기능뿐입니다.

## 9. PC 쪽 정책 (`local.yaml`)

PC 사용자가 정하는 규칙이며, 서버가 무엇을 요청하든 이것이 우선합니다.
```yaml
allowed_paths: ['C:\Users\alice\Documents']   # PC 기능이 볼 수 있는 폴더
capabilities:          # PC 기능별 allow | ask | deny (기본: read_file·screenshot은 ask, 나머지 allow)
  screenshot: deny
mcp_servers:           # PC MCP 서버별 도구 호출 규칙 (기본 ask)
  pc-notes: allow
```

## 10. 시험하기

```bash
python demo/publish.py --out demo/_work --repo-base http://127.0.0.1:8900/   # 패키지와 해시
python demo/run_demo.py                                                     # 게이트웨이 + PC 런타임 시연
python -m fleet.client --token-file <root>/local-token.txt ask report-builder "A팀"   # 질문에는 터미널에서 답
python -m pytest -q
```
테스트에 에이전트를 추가하려면 [`tests/conftest.py`](../tests/conftest.py)의 `ASKER`·`FAQ_PC` 항목처럼 카탈로그 항목을 넣고,
[`tests/test_pc_side.py`](../tests/test_pc_side.py)처럼 `fleet.client.ask`로 실제 A2A 요청을 보내 확인합니다.

## 11. 배포 전 확인

- [ ] `id`·`version`·`description`을 정했고, 버전을 올릴 때마다 패키지 파일 이름과 SHA-256을 새로 적었다
- [ ] 명령줄은 항목 하나가 인자 하나이고, 셸 문법에 기대지 않는다
- [ ] 파라미터마다 `pattern`/`choices`/`min`·`max`로 범위를 좁혔다
- [ ] 비밀값은 카탈로그가 아니라 호스트 환경 변수(`${이름}`)나 게이트웨이 설정에 있다
- [ ] PC 정보가 필요하면 꼭 필요한 기능만 `client_capabilities`에 적었다 (서버 에이전트)
- [ ] PC에 설치되는 에이전트·MCP 서버는 사용자 데이터를 버전 폴더 밖에 둔다
- [ ] 오류를 종료 코드·`error` 메시지·HTTP 상태·`ToolError`로 알린다 (조용히 빈 답을 내지 않는다)
- [ ] `stdio-agent`는 ASCII JSON 한 줄씩 쓰고 줄마다 flush한다
