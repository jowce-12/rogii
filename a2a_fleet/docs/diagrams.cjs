// Draws the architecture figures of docs/ARCHITECTURE.md as hand-placed SVG, and renders each to PNG.
//   node docs/diagrams.cjs            (from the a2a_fleet folder; PNGs need Node Playwright)
// Edit the coordinates here, not the generated files in docs/img/.
'use strict';

const fs = require('fs');
const path = require('path');

const OUT = path.join(__dirname, 'img');
const FONT = "'Noto Sans KR','Malgun Gothic','Apple SD Gothic Neo',sans-serif";
const INK = '#1f2937';
const MUTED = '#4b5563';
const LINE = '#374151';
const PC = { zone: '#fff8ec', zoneStroke: '#efc46e', box: '#c98a1c' };
const SERVER = { zone: '#eef3fc', zoneStroke: '#a8bff0', box: '#4f76c7' };
const ASK = { stroke: '#c2410c', fill: '#fff1e6' }; // steps where the PC or the person decides

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// Rough text width, to warn when a label would not fit its box.
function width(s, size) {
  let w = 0;
  for (const ch of String(s)) w += ch.codePointAt(0) > 0x2e80 ? size : ch === ' ' ? size * 0.3 : size * 0.58;
  return w;
}

class Figure {
  constructor(w, h, label) {
    this.w = w;
    this.h = h;
    this.label = label;
    this.parts = [];
  }

  add(s) {
    this.parts.push(s);
  }

  rect(x, y, w, h, { fill = '#fff', stroke = LINE, rx = 10, sw = 1.5, dash = null } = {}) {
    this.add(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`);
  }

  text(x, y, s, { size = 13, weight = 400, anchor = 'middle', fill = INK, rotate = null } = {}) {
    const turn = rotate === null ? '' : ` transform="rotate(${rotate} ${x} ${y})"`;
    this.add(`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}" fill="${fill}"${turn}>${esc(s)}</text>`);
  }

  // A box with a bold title and lines under it; `ask` marks a step where the PC or the person decides.
  box(x, y, w, h, title, lines = [], { stroke = LINE, ask = false, size = 14, lineSize = 12.5, pill = false } = {}) {
    this.rect(x, y, w, h, { fill: ask ? ASK.fill : '#fff', stroke: ask ? ASK.stroke : stroke, rx: pill ? h / 2 : 10, sw: ask ? 2 : 1.5 });
    const block = size + lines.length * (lineSize + 6);
    let ty = y + (h - block) / 2 + size - 1;
    this.text(x + w / 2, ty, title, { size, weight: 700 });
    this.fit(title, size, w, 'bold');
    for (const line of lines) {
      ty += lineSize + 6;
      this.text(x + w / 2, ty, line, { size: lineSize, fill: MUTED });
      this.fit(line, lineSize, w);
    }
  }

  diamond(cx, cy, w, h, lines, { stroke = LINE } = {}) {
    this.add(`<polygon points="${cx},${cy - h / 2} ${cx + w / 2},${cy} ${cx},${cy + h / 2} ${cx - w / 2},${cy}" fill="#fff" stroke="${stroke}" stroke-width="1.5"/>`);
    const top = cy - ((lines.length - 1) * 18) / 2 + 5;
    lines.forEach((line, i) => {
      this.text(cx, top + i * 18, line, { size: 13, weight: i === 0 ? 700 : 400, fill: i === 0 ? INK : MUTED });
      this.fit(line, 13, w * 0.62);
    });
  }

  // A line through `points`, ending in an arrowhead; `label` is placed at `at` = [x, y, anchor].
  arrow(points, { label = null, at = null, ask = false, dash = false, size = 12.5, start = false, dot = null, halo = false } = {}) {
    const color = ask ? ASK.stroke : LINE;
    const marker = ask ? 'head-ask' : 'head';
    const d = points.map(([x, y]) => `${x},${y}`).join(' ');
    this.add(`<polyline points="${d}" fill="none" stroke="${color}" stroke-width="${ask ? 2 : 1.6}"${dash ? ' stroke-dasharray="6 4"' : ''} marker-end="url(#${marker})"${start ? ` marker-start="url(#${marker})"` : ''}/>`);
    if (dot !== null) this.add(`<circle cx="${dot[0]}" cy="${dot[1]}" r="4" fill="${SERVER.box}"/>`);
    if (label) {
      const [x, y, anchor = 'middle'] = at;
      if (halo) {
        const w = width(label, size) * 0.95 + 12;
        const left = anchor === 'middle' ? x - w / 2 : anchor === 'end' ? x - w : x;
        this.add(`<rect x="${left}" y="${y - size - 1}" width="${w}" height="${size + 7}" rx="4" fill="#ffffff" fill-opacity="0.92"/>`);
      }
      this.text(x, y, label, { size, anchor, fill: ask ? ASK.stroke : INK, weight: ask ? 700 : 400 });
    }
  }

  fit(s, size, w, kind = '') {
    const need = width(s, size) * (kind === 'bold' ? 1.06 : 1) + 12;
    if (need > w) console.warn(`  does not fit (${Math.round(need)} > ${w}px): ${s}`);
  }

  svg() {
    const head = `<marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${LINE}"/></marker>`
      + `<marker id="head-ask" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${ASK.stroke}"/></marker>`;
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${this.w} ${this.h}" width="${this.w}" height="${this.h}" role="img" aria-label="${esc(this.label)}" font-family="${esc(FONT)}">\n`
      + `<defs>${head}</defs>\n<rect width="${this.w}" height="${this.h}" fill="#ffffff"/>\n${this.parts.join('\n')}\n</svg>\n`;
  }
}

function heading(f, title, subtitle) {
  f.text(40, 44, title, { size: 21, weight: 700, anchor: 'start' });
  f.text(40, 70, subtitle, { size: 13.5, anchor: 'start', fill: MUTED });
}

// 1. The parts and how they connect.
function architecture() {
  const f = new Figure(1260, 676, '사용자 PC의 로컬 런타임이 중앙 게이트웨이에 연결하고, 서버 에이전트의 PC 요청은 같은 연결로 돌아와 PC가 판단한다');
  heading(f, 'a2a_fleet 전체 구조', '사용자는 자기 PC의 로컬 런타임에만 요청합니다. 에이전트가 서버에서 돌든 PC에서 돌든 같은 방식입니다.');

  f.rect(20, 92, 480, 560, { fill: PC.zone, stroke: PC.zoneStroke, rx: 16 });
  f.text(40, 122, '사용자 PC (Windows)', { size: 16, weight: 700, anchor: 'start' });
  f.rect(760, 92, 480, 560, { fill: SERVER.zone, stroke: SERVER.zoneStroke, rx: 16 });
  f.text(780, 122, '중앙 서버 (Linux)', { size: 16, weight: 700, anchor: 'start' });

  // PC side.
  f.box(40, 140, 330, 58, '사용자', ['브라우저 화면 · CLI · 사내 앱'], { stroke: PC.box });
  f.arrow([[205, 198], [205, 246]], { label: 'A2A · 127.0.0.1 · 로컬 토큰', at: [215, 227, 'start'] });
  f.box(40, 246, 440, 116, '로컬 런타임 (a2a-fleet-local.exe)', [
    'PC 정책: 기능 · MCP 서버별 allow / ask / deny',
    '공유 폴더 범위 · 동의 카드 · 질문 카드',
    '감사 로그 (audit.jsonl) · 설치는 동의 후, SHA-256 확인',
  ], { stroke: PC.box, size: 15 });
  const pcBoxes = [
    ['PC 기능', ['시스템 정보', '폴더 · 파일 읽기', '디스크 · 화면 캡처'], '읽기'],
    ['PC 실행 에이전트', ['cli · stdio · http', 'openai-http', '질문 가능'], '실행'],
    ['PC의 MCP 서버', ['서버 Claude·pi가 씀', '예: pc-notes', '호출마다 PC 정책'], '도구 호출'],
  ];
  pcBoxes.forEach(([title, lines, verb], i) => {
    const x = 40 + i * 150;
    f.arrow([[x + 70, 362], [x + 70, 440]], { label: verb, at: [x + 78, 405, 'start'] });
    f.box(x, 440, 140, 116, title, lines, { stroke: PC.box, size: 13.5, lineSize: 12 });
  });
  f.text(40, 630, 'PC 밖으로 나가는 것은 PC 정책과 사용자가 허락한 것뿐', { size: 13, anchor: 'start', fill: PC.box, weight: 700 });

  // Server side.
  f.box(780, 140, 440, 58, '패키지 저장소', ['에이전트 zip · SHA-256 (카탈로그에 기록)'], { stroke: SERVER.box });
  f.arrow([[1000, 198], [1000, 246]], { label: '서버 에이전트 설치', at: [1010, 227, 'start'] });
  f.box(780, 246, 440, 116, '게이트웨이 (fleet.gateway)', [
    '사용자 인증 (토큰, 이후 SSO) · 에이전트별 접근 제한',
    '카탈로그: 형태 · 실행 위치 · PC에 요청할 수 있는 것',
    '사용자별 대화 · PC 응답 대기 (input-required)',
  ], { stroke: SERVER.box, size: 15 });
  const serverBoxes = [
    ['서버 에이전트', ['cli · stdio · http', 'openai-http (상주)', '작업 중 PC에 요청'], '실행'],
    ['Claude · pi', ['pi: GLM-5.3 등', '도구 = MCP + PC 기능', '모델 키는 서버에만'], '실행'],
    ['서버 MCP 서버', ['DB · Jira 등', '모든 대화가 공유', '사용자별 접근 제한'], null],
  ];
  serverBoxes.forEach(([title, lines, verb], i) => {
    const x = 780 + i * 150;
    if (verb) f.arrow([[x + 70, 362], [x + 70, 440]], { label: verb, at: [x + 78, 405, 'start'] });
    f.box(x, 440, 140, 116, title, lines, { stroke: SERVER.box, size: 13.5, lineSize: 12 });
  });
  f.arrow([[1000, 556], [1000, 578], [1150, 578], [1150, 556]], { label: '도구 호출', at: [1075, 596] });
  f.text(780, 630, '사용자는 키를 등록하지 않음 · PC로 들어오는 연결 없음', { size: 13, anchor: 'start', fill: SERVER.box, weight: 700 });

  // Between the two machines: one connection the PC opens.
  f.arrow([[480, 282], [780, 282]], { label: '① 요청 (A2A · 사용자 토큰)', at: [630, 274] });
  f.arrow([[780, 318], [480, 318]], { label: '② PC 정보 · 도구 · 질문 요청', at: [630, 310], ask: true });
  f.arrow([[780, 350], [480, 350]], { label: '③ 진행 상황 · 답 (스트리밍)', at: [630, 342] });
  f.text(630, 384, '①②③ 모두 PC가 연 연결 하나로', { size: 12, fill: MUTED });
  f.text(630, 402, '(방화벽 · NAT 뒤에서도 동작)', { size: 12, fill: MUTED });
  f.arrow([[780, 168], [440, 168], [440, 246]], { label: '④ PC용 패키지 받기 (SHA-256 확인)', at: [610, 160], dash: true });
  return f;
}

// 2. What happens to one request.
function flow() {
  const f = new Figure(1260, 1000, '요청은 실행 위치에 따라 PC 또는 서버로 가고, PC가 필요한 모든 순간에는 PC가 판단한다');
  heading(f, '요청 하나가 처리되는 순서', '실행 위치(runs_on)에 따라 갈리고, PC의 정보 · 도구 · 사람이 필요하면 언제나 PC 쪽에서 결정합니다 (주황색).');

  f.box(480, 96, 300, 46, '사용자가 에이전트에게 요청', [], { pill: true });
  f.arrow([[630, 142], [630, 172]]);
  f.box(430, 172, 400, 52, '로컬 런타임이 받음', ['127.0.0.1 · 로컬 토큰 · 이 사용자가 쓸 수 있는 에이전트만'], { stroke: PC.box });
  f.arrow([[630, 224], [630, 248]]);
  f.diamond(630, 296, 250, 96, ['어디서 실행?', '카탈로그의 runs_on']);
  f.arrow([[505, 296], [330, 296], [330, 358]], { label: 'PC (client)', at: [418, 288] });
  f.arrow([[755, 296], [880, 296], [880, 380]], { label: '서버 (server)', at: [818, 288] });

  // PC branch.
  f.diamond(330, 400, 220, 84, ['설치돼 있나?']);
  f.arrow([[330, 442], [330, 480]], { label: '아니오', at: [338, 466, 'start'] });
  f.box(210, 480, 240, 56, '설치 동의 카드', ['이름 · 버전 · 설명을 보고 결정'], { ask: true });
  f.arrow([[210, 508], [162, 508]], { label: '거부', at: [186, 500] });
  f.box(40, 488, 122, 40, '거절로 끝', [], { pill: true, size: 13 });
  f.arrow([[330, 536], [330, 566]], { label: '허용', at: [338, 556, 'start'] });
  f.box(210, 566, 240, 56, '패키지 받기 · 설치', ['SHA-256이 맞을 때만 풀고 실행'], { stroke: PC.box });
  f.arrow([[330, 622], [330, 652]]);
  f.arrow([[440, 400], [500, 400], [500, 680], [450, 680]], { label: '예', at: [470, 392] });
  f.box(210, 652, 240, 56, 'PC에서 실행', ['cli · stdio · http · openai-http'], { stroke: PC.box });
  f.arrow([[330, 708], [330, 748]]);
  f.diamond(330, 790, 220, 84, ['사람에게 물을 것?', 'stdio의 question']);
  f.arrow([[220, 790], [192, 790]], { label: '예', at: [206, 782] });
  f.box(30, 762, 162, 56, '질문 카드', ['사람의 답을 전달'], { ask: true, size: 13.5 });
  f.arrow([[111, 762], [111, 680], [210, 680]], { label: '답을 받고 계속', at: [118, 724, 'start'] });
  f.arrow([[330, 832], [330, 942], [390, 942]], { label: '아니오', at: [338, 858, 'start'] });

  // Server branch.
  f.box(760, 380, 240, 56, '게이트웨이로 전달', ['A2A · 사용자 토큰'], { stroke: SERVER.box });
  f.arrow([[880, 436], [880, 466]]);
  f.box(760, 466, 240, 56, '인증 · 접근 제한 확인', ['allowed_users (에이전트 · MCP 서버별)'], { stroke: SERVER.box });
  f.arrow([[880, 522], [880, 552]]);
  f.box(760, 552, 240, 56, '서버 에이전트 실행', ['Claude · pi · exe · stdio · http'], { stroke: SERVER.box });
  f.arrow([[880, 608], [880, 648]]);
  f.diamond(880, 690, 240, 84, ['PC가 필요한가?', 'PC 정보 · PC 도구 · 질문']);
  f.arrow([[1000, 690], [1030, 690]], { label: '예', at: [1015, 682] });
  f.box(1030, 626, 210, 128, 'PC가 판단', [
    '게이트웨이 · PC가 각각 선언 확인',
    'PC 정책 allow / ask / deny',
    'ask면 동의 카드 · 질문 카드',
    '결과 또는 거절을 반환',
  ], { ask: true, lineSize: 12 });
  f.arrow([[1135, 626], [1135, 580], [1000, 580]], { label: '결과를 받고 계속', at: [1068, 572] });
  f.arrow([[880, 732], [880, 942], [870, 942]], { label: '아니오', at: [888, 758, 'start'] });

  f.box(390, 920, 480, 46, '답이 사용자에게 스트리밍 · 모든 결정은 PC 감사 로그에', [], { pill: true });
  return f;
}

// 3. The newest path step by step: Claude on the server using an MCP server on the PC.
function pcMcp() {
  const lanes = [
    ['사용자', '브라우저 화면', 125, PC.box],
    ['로컬 런타임', 'PC 정책 · 감사 로그', 360, PC.box],
    ['pc-notes', 'PC의 MCP 서버', 585, PC.box],
    ['게이트웨이', '선언 · 접근 확인', 840, SERVER.box],
    ['notes-assistant', 'Claude 에이전트', 1070, SERVER.box],
  ];
  const X = Object.fromEntries(lanes.map(([name, , x]) => [name, x]));
  const rows = [
    ['사용자', '로컬 런타임', '“우유 사기 메모해 줘”'],
    ['로컬 런타임', '게이트웨이', 'A2A 요청 (사용자 토큰)'],
    ['게이트웨이', 'notes-assistant', '대화 시작'],
    ['notes-assistant', '로컬 런타임', 'pc-notes 도구 목록 요청 (mcp_tools)', { ask: true, via: true }],
    ['로컬 런타임', '사용자', '설치 동의 카드 (아직 설치 안 됨)', { ask: true }],
    ['사용자', '로컬 런타임', '허용'],
    ['로컬 런타임', 'pc-notes', '설치 · 시작 · 도구 목록'],
    ['pc-notes', '로컬 런타임', 'add_note · list_notes', { back: true }],
    ['로컬 런타임', 'notes-assistant', '도구 목록', { back: true, via: true }],
    ['notes-assistant', '로컬 런타임', 'add_note 호출 요청 (mcp_call)', { ask: true, via: true }],
    ['로컬 런타임', '사용자', 'PC 도구 실행 카드 (PC 정책: ask)', { ask: true }],
    ['사용자', '로컬 런타임', '허용'],
    ['로컬 런타임', 'pc-notes', 'add_note 실행'],
    ['pc-notes', '로컬 런타임', '메모 #1 저장', { back: true }],
    ['로컬 런타임', 'notes-assistant', '결과', { back: true, via: true }],
    ['notes-assistant', '사용자', '“메모했습니다” (스트리밍)', { back: true, via: true }],
  ];
  const top = 196;
  const step = 44;
  const bottom = top + (rows.length - 1) * step + 36;
  const f = new Figure(1240, bottom + 76, '서버의 Claude 에이전트가 PC의 MCP 서버를 쓸 때: 처음 한 번 설치 동의, 도구를 쓸 때마다 PC 정책에 따른 확인');
  heading(f, '예: 서버의 Claude가 PC의 MCP 도구를 쓰는 순서', '처음 한 번은 설치 동의, 그다음은 도구를 쓸 때마다 PC 정책(기본 ask)에 따라 확인합니다. 점은 게이트웨이를 거치는 곳입니다.');

  f.rect(20, 96, 680, bottom - 66, { fill: PC.zone, stroke: PC.zoneStroke, rx: 16 });
  f.rect(720, 96, 500, bottom - 66, { fill: SERVER.zone, stroke: SERVER.zoneStroke, rx: 16 });
  f.text(36, 118, '사용자 PC', { size: 13, weight: 700, anchor: 'start', fill: PC.box });
  f.text(736, 118, '중앙 서버', { size: 13, weight: 700, anchor: 'start', fill: SERVER.box });
  for (const [name, sub, x, stroke] of lanes) {
    f.add(`<line x1="${x}" y1="${172}" x2="${x}" y2="${bottom}" stroke="#9ca3af" stroke-width="1.2" stroke-dasharray="4 4"/>`);
    f.box(x - 95, 124, 190, 48, name, [sub], { stroke, size: 14, lineSize: 11.5 });
  }
  rows.forEach(([from, to, label, opts = {}], i) => {
    const y = top + i * step;
    const x1 = X[from];
    const x2 = X[to];
    const dir = Math.sign(x2 - x1);
    const crossesGateway = opts.via && Math.min(x1, x2) < X['게이트웨이'] && Math.max(x1, x2) > X['게이트웨이'];
    f.text(30, y + 4, String(i + 1), { size: 12, weight: 700, fill: MUTED, anchor: 'start' });
    f.arrow([[x1 + dir * 4, y], [x2 - dir * 6, y]], {
      label,
      at: [(x1 + x2) / 2, y - 7],
      ask: opts.ask,
      dash: opts.back,
      dot: crossesGateway ? [X['게이트웨이'], y] : null,
      halo: true,
    });
  });
  // Brackets: what happens once, and what happens on every call.
  const bracket = (first, last, text) => {
    const y1 = top + (first - 1) * step - 10;
    const y2 = top + (last - 1) * step + 10;
    f.add(`<polyline points="1176,${y1} 1186,${y1} 1186,${y2} 1176,${y2}" fill="none" stroke="${MUTED}" stroke-width="1.4"/>`);
    f.text(1198, (y1 + y2) / 2, text, { size: 12.5, weight: 700, fill: MUTED, rotate: 90 });
  };
  bracket(4, 9, '대화를 시작할 때 한 번');
  bracket(10, 15, '도구를 쓸 때마다');
  return f;
}

function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const figures = { architecture: architecture(), flow: flow(), 'pc-mcp-sequence': pcMcp() };
  for (const [name, figure] of Object.entries(figures)) {
    fs.writeFileSync(path.join(OUT, `${name}.svg`), figure.svg());
    console.log(`wrote img/${name}.svg`);
  }
  let chromium;
  try {
    ({ chromium } = require('playwright'));
  } catch {
    console.log('Node Playwright not found: SVGs written, PNGs not rendered');
    return;
  }
  (async () => {
    const browser = await chromium.launch();
    for (const [name, figure] of Object.entries(figures)) {
      const page = await browser.newPage({ viewport: { width: figure.w, height: figure.h }, deviceScaleFactor: 2 });
      await page.setContent(`<!doctype html><html><body style="margin:0">${figure.svg()}</body></html>`);
      await page.evaluate(() => document.fonts.ready);
      await page.locator('svg').screenshot({ path: path.join(OUT, `${name}.png`) });
      await page.close();
      console.log(`rendered img/${name}.png`);
    }
    await browser.close();
  })().catch((error) => {
    console.error(error);
    process.exit(1);
  });
}

main();
