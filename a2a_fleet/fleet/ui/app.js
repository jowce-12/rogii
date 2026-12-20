// Browser screens of the a2a_fleet local runtime.
// Everything the agents send is inserted as text (textContent), never as HTML.
'use strict';

const CAPABILITY_LABELS = {
  system_info: '시스템 정보',
  list_roots: '공유 폴더 목록',
  disk_usage: '디스크 사용량',
  list_dir: '폴더 목록',
  read_file: '파일 읽기',
  screenshot: '화면 캡처',
  mcp_tools: 'PC 도구 목록',
  mcp_call: 'PC 도구 실행',
};
const STATE_LABELS = {
  'not-installed': '설치 안 됨',
  ready: '설치됨',
  running: '실행 중',
  stopped: '설치됨',
  outdated: '업데이트 필요',
};
const END_LABELS = {
  failed: '실패했습니다',
  rejected: '거절되었습니다',
  canceled: '취소되었습니다',
  'input-required': '답을 기다리다 멈췄습니다',
  error: '오류가 났습니다',
};

const state = {
  agents: [],
  current: null,
  busy: false,
  files: [],
  logs: new Map(),
  contexts: JSON.parse(sessionStorage.getItem('fleet-contexts') || '{}'),
};

const $ = (selector) => document.querySelector(selector);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function post(path, body) {
  return fetch(`/ui/api/${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Fleet-UI': '1' },
    body: JSON.stringify(body),
  });
}

async function errorText(response) {
  try {
    return (await response.json()).error || `HTTP ${response.status}`;
  } catch {
    return `HTTP ${response.status}`;
  }
}

function saveContexts() {
  sessionStorage.setItem('fleet-contexts', JSON.stringify(state.contexts));
}

function scrollDown() {
  const log = $('#log');
  log.scrollTop = log.scrollHeight;
}

// --- agents -------------------------------------------------------------------

async function loadAgents() {
  const response = await fetch('/ui/api/agents');
  if (response.status === 401) {
    location.reload();
    return;
  }
  const problem = $('#agents-error');
  if (!response.ok) {
    problem.textContent = await errorText(response);
    problem.hidden = false;
    return;
  }
  problem.hidden = true;
  state.agents = (await response.json()).agents;
  renderAgents();
}

function renderAgents() {
  const items = state.agents.map((agent) => {
    const item = el('li');
    const button = el('button', 'agent');
    button.type = 'button';
    button.dataset.id = agent.id;
    if (state.current && state.current.id === agent.id) button.classList.add('selected');

    const top = el('span', 'agent-top');
    top.append(el('span', 'agent-name', agent.id));
    top.append(el('span', `badge ${agent.runs_on}`, agent.runs_on === 'client' ? '이 PC' : '서버'));
    button.append(top);
    button.append(el('span', 'agent-desc', agent.description || ''));

    const notes = [];
    if (agent.state) notes.push(STATE_LABELS[agent.state] || agent.state);
    const onPc = agent.pc_mcp_servers || [];
    const onServer = (agent.mcp_servers || []).filter((s) => !onPc.includes(s));
    if (onServer.length) notes.push(`MCP: ${onServer.join(', ')}`);
    if (onPc.length) notes.push(`PC 도구: ${onPc.join(', ')}`);
    if (agent.client_capabilities && agent.client_capabilities.length) {
      notes.push(`PC 정보: ${agent.client_capabilities.map((c) => CAPABILITY_LABELS[c] || c).join(', ')}`);
    }
    if (notes.length) button.append(el('span', 'agent-notes', notes.join(' · ')));

    button.addEventListener('click', () => select(agent.id));
    item.append(button);
    return item;
  });
  $('#agents').replaceChildren(...items);
}

function select(id) {
  const agent = state.agents.find((item) => item.id === id);
  if (!agent) return;
  state.current = agent;
  $('#agent-name').textContent = agent.id;
  $('#agent-desc').textContent = agent.description || '';
  $('#empty').hidden = true;
  for (const [key, section] of state.logs) section.hidden = key !== id;
  logFor(id).hidden = false;
  renderAgents();
  setComposer(!state.busy);
  $('#text').focus();
  scrollDown();
}

function logFor(id) {
  if (!state.logs.has(id)) {
    const section = el('div', 'agent-log');
    $('#log').append(section);
    state.logs.set(id, section);
  }
  return state.logs.get(id);
}

function setComposer(enabled) {
  const ready = enabled && state.current !== null;
  $('#text').disabled = !ready;
  $('#send').disabled = !ready;
  $('#file-input').disabled = !ready;
  $('#new-chat').disabled = !ready;
}

// --- one request ----------------------------------------------------------------

function userBubble(text, names) {
  const bubble = el('div', 'message user');
  bubble.append(el('div', 'message-text', text));
  if (names.length) bubble.append(el('div', 'message-files', `첨부: ${names.join(', ')}`));
  return bubble;
}

// An agent's reply is a timeline: progress lines, text and questions, in the order they happened.
function agentReply(id) {
  const root = el('div', 'message agent');
  root.append(el('div', 'message-author', id));
  const status = el('div', 'status', '보내는 중…');
  root.append(status);
  return { root, status, text: null };
}

function addToReply(reply, node) {
  reply.root.insertBefore(node, reply.status);
}

function addText(reply, text) {
  if (!reply.text) {
    text = text.replace(/^\n+/, ''); // a new block needs no leading blank lines
    if (!text) return;
    reply.text = el('div', 'message-text');
    addToReply(reply, reply.text);
  }
  reply.text.textContent += text;
}

function describeArgs(detail) {
  const rows = [];
  if (detail.kind === 'install') {
    if (detail.description) rows.push(['설명', detail.description]);
    rows.push(['버전', detail.version]);
    if (detail.used_by) rows.push(['사용하는 에이전트', detail.used_by]);
    return rows;
  }
  if (detail.kind === 'mcp_call') {
    const args = detail.args || {};
    rows.push(['도구', `${args.server}: ${args.tool}`]);
    for (const [key, value] of Object.entries(args.arguments || {})) {
      rows.push([key, typeof value === 'string' ? value : JSON.stringify(value)]);
    }
    return rows;
  }
  const args = detail.args || {};
  if (args.path) rows.push(['경로', args.path]);
  if (args.max_bytes !== undefined) rows.push(['최대 크기', `${args.max_bytes} 바이트${args.from_end ? ' (끝부분)' : ''}`]);
  if (args.limit !== undefined) rows.push(['개수', String(args.limit)]);
  for (const [key, value] of Object.entries(args)) {
    if (!['path', 'max_bytes', 'from_end', 'limit'].includes(key)) rows.push([key, JSON.stringify(value)]);
  }
  return rows;
}

function consentCard(question) {
  const detail = question.detail || {};
  const install = detail.kind === 'install';
  const card = el('div', 'card consent');
  let title;
  let note;
  if (install) {
    title = `설치 요청 · ${detail.agent} ${detail.version}`;
    note = detail.used_by
      ? `${detail.used_by} 에이전트가 쓰는 도구(MCP 서버)를 이 PC에 설치해 실행합니다. 도구를 실제로 쓸 때마다 다시 묻습니다(PC 설정에 따라).`
      : '이 에이전트를 이 PC에 설치해 실행합니다.';
  } else if (detail.kind === 'mcp_call') {
    title = `PC 도구 실행 · ${(detail.args || {}).server}`;
    note = `요청한 에이전트: ${detail.agent} (서버에서 실행). 허용하면 이 PC에서 도구를 실행하고 결과를 그 에이전트에게 전달하며, 이번 한 번에만 적용됩니다.`;
  } else {
    title = `PC 정보 요청 · ${CAPABILITY_LABELS[detail.capability] || detail.capability}`;
    note = `요청한 에이전트: ${detail.agent} (서버에서 실행). 허용하면 결과가 그 에이전트에게 전달되며, 이번 한 번에만 적용됩니다.`;
  }
  card.append(el('div', 'card-title', title));
  card.append(el('p', 'card-note muted', note));
  const rows = describeArgs(detail);
  if (rows.length) {
    const list = el('dl', 'card-details');
    for (const [key, value] of rows) list.append(el('dt', null, key), el('dd', null, value));
    card.append(list);
  }
  const buttons = el('div', 'card-actions');
  const allow = el('button', 'primary', install ? '설치' : '허용');
  const deny = el('button', null, '거부');
  allow.type = deny.type = 'button';
  const decided = el('span', 'decision muted');
  async function decide(approve) {
    allow.disabled = deny.disabled = true;
    const response = await post('answer', { id: question.id, approve });
    decided.textContent = response.ok ? (approve ? '허용했습니다' : '거부했습니다') : `전달 실패: ${await errorText(response)}`;
  }
  allow.addEventListener('click', () => decide(true));
  deny.addEventListener('click', () => decide(false));
  buttons.append(allow, deny, decided);
  card.append(buttons);
  return card;
}

function textQuestion(question) {
  const card = el('div', 'card question');
  card.append(el('div', 'card-title', question.text || '에이전트가 답을 기다립니다'));
  const form = el('form', 'card-actions');
  const input = el('input');
  input.type = 'text';
  const submit = el('button', 'primary', '답하기');
  submit.type = 'submit';
  form.append(input, submit);
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    input.disabled = submit.disabled = true;
    const response = await post('answer', { id: question.id, text: input.value });
    if (!response.ok) form.append(el('span', 'decision error', await errorText(response)));
  });
  card.append(form);
  return card;
}

function handle(event, reply, agentId) {
  switch (event.type) {
    case 'progress':
      addToReply(reply, el('div', 'step', event.text));
      reply.text = null;
      break;
    case 'output':
      addText(reply, event.text);
      reply.status.textContent = '작업 중…';
      break;
    case 'question':
      reply.status.textContent = '답을 기다립니다';
      addToReply(reply, event.kind === 'consent' ? consentCard(event) : textQuestion(event));
      reply.text = null;
      break;
    case 'end':
      if (event.context_id) {
        state.contexts[agentId] = event.context_id;
        saveContexts();
      }
      if (event.state === 'completed') {
        reply.status.textContent = '';
        reply.status.hidden = true;
      } else {
        reply.status.textContent = `${END_LABELS[event.state] || event.state}${event.detail ? `: ${event.detail}` : ''}`;
        reply.status.classList.add('error');
      }
      break;
    default:
      break;
  }
  scrollDown();
}

async function send(event) {
  event.preventDefault();
  const text = $('#text').value.trim();
  const agent = state.current;
  if (!agent || state.busy || !text) return;

  const log = logFor(agent.id);
  const files = state.files;
  log.append(userBubble(text, files.map((file) => file.name)));
  const reply = agentReply(agent.id);
  log.append(reply.root);
  $('#text').value = '';
  state.files = [];
  renderFiles();
  state.busy = true;
  setComposer(false);
  scrollDown();

  try {
    const response = await post('ask', {
      agent: agent.id,
      text,
      context_id: state.contexts[agent.id] || null,
      attachments: files.map(({ name, media_type, data }) => ({ name, media_type, data })),
    });
    if (!response.ok) {
      handle({ type: 'end', state: 'error', detail: await errorText(response) }, reply, agent.id);
      return;
    }
    reply.status.textContent = '작업 중…';
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        if (line.trim()) handle(JSON.parse(line), reply, agent.id);
      }
    }
  } catch (error) {
    handle({ type: 'end', state: 'error', detail: String(error) }, reply, agent.id);
  } finally {
    state.busy = false;
    setComposer(true);
    if (agent.runs_on === 'client') loadAgents(); // the install state may have changed
    $('#text').focus();
  }
}

// --- attachments ----------------------------------------------------------------

function readAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(',', 2)[1] || '');
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

async function addFiles(fileList) {
  for (const file of fileList) {
    state.files.push({ name: file.name, media_type: file.type, data: await readAsBase64(file) });
  }
  renderFiles();
}

function renderFiles() {
  const chips = state.files.map((file, index) => {
    const chip = el('li', 'chip', file.name);
    const remove = el('button', 'chip-remove', '×');
    remove.type = 'button';
    remove.setAttribute('aria-label', `${file.name} 빼기`);
    remove.addEventListener('click', () => {
      state.files.splice(index, 1);
      renderFiles();
    });
    chip.append(remove);
    return chip;
  });
  $('#files').replaceChildren(...chips);
}

// --- wiring -----------------------------------------------------------------------

$('#composer').addEventListener('submit', send);
$('#text').addEventListener('keydown', (event) => {
  // Korean and other IMEs use Enter to finish composing a character: never send then.
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('#composer').requestSubmit();
  }
});
$('#file-input').addEventListener('change', async (event) => {
  await addFiles(event.target.files);
  event.target.value = '';
});
$('#new-chat').addEventListener('click', () => {
  if (!state.current) return;
  delete state.contexts[state.current.id];
  saveContexts();
  logFor(state.current.id).append(el('div', 'divider', '새 대화'));
  scrollDown();
});
$('#stop').addEventListener('click', async () => {
  if (!confirm('로컬 런타임을 종료할까요? 다시 쓰려면 a2a-fleet-local을 다시 실행해야 합니다.')) return;
  const response = await post('shutdown', {});
  if (response.status === 202) {
    document.body.replaceChildren(el('main', 'stopped', '로컬 런타임을 종료했습니다. 이 창을 닫아도 됩니다.'));
  } else {
    alert(await errorText(response));
  }
});

loadAgents();
