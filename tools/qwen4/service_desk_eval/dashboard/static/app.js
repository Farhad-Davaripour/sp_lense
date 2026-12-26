'use strict';
const q = (s) => document.querySelector(s);
const esc = (v) =>
  String(v ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  );
const nameOf = (s) =>
  String(s || '')
    .replaceAll('_', ' ')
    .replace(/^./, (c) => c.toUpperCase());
const dollars = (n) =>
  new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 2,
  }).format(n || 0);
const when = (t, day = false) =>
  t
    ? new Date(Date.parse(t) - 6 * 3600000).toLocaleString('en-US', {
        timeZone: 'UTC',
        ...(day ? { month: 'short', day: 'numeric' } : {}),
        hour: 'numeric',
        minute: '2-digit',
        hour12: true,
      })
    : '';
const number = (a) => '#' + String(a.number).padStart(3, '0');
const stampTime = (t) =>
  new Date(Date.parse(t) - 21600000)
    .toLocaleString('en-US', {
      timeZone: 'UTC',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hourCycle: 'h23',
    })
    .replace(' at ', ' · ')
    .replace(', ', ' · ') + ' ABT';
const latest = () => byTime(group(data.games))[0]?.a.number;
const last = (a) => (a.number === latest() ? '<em class="latest">Latest</em>' : '');
const icoPaths = {
  layout:
    '<rect x="3" y="3" width="7.5" height="7.5" rx="1.6"/><rect x="13.5" y="3" width="7.5" height="7.5" rx="1.6"/><rect x="3" y="13.5" width="7.5" height="7.5" rx="1.6"/><rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1.6"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 6.8V12l3.6 2.2"/>',
  settings:
    '<path d="m10 2-.7 2.6-1.8.9-2.6-.8L2.8 8.3 4.7 10v3.6l-1.9 2.1L5 19.4l2.5-.9 1.8.9.7 2.6h4l.7-2.6 1.8-.9 2.5.9 2.2-3.7-1.9-2.1V10l1.9-1.8L19 4.6l-2.5.9-1.8-.9L14 2Z"/><circle cx="12" cy="12" r="3.3"/>',
  refresh: '<path d="M20 4v5h-5M4 20v-5h5M4 9A8.3 8.3 0 0 1 18 6l2 3M4 15l2 3a8.3 8.3 0 0 0 14-3"/>',
  play: '<path stroke="none" fill="currentColor" d="M5.5 4.5Q5.5 2.2 7.6 3.4L20 10.8q1.9 1.2 0 2.4L7.6 20.6Q5.5 21.8 5.5 19.5Z"/>',
  stack: '<path d="m12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
  pause: '<path stroke-width="3.2" d="M8.5 5v14m7-14v14"/>',
  search: '<circle cx="10.5" cy="10.5" r="7"/><path d="m16 16 5 5"/>',
  filter:
    '<path d="M3 7h3m5 0h10M3 17h10m5 0h3"/><circle cx="8.5" cy="7" r="2.5"/><circle cx="15.5" cy="17" r="2.5"/>',
  chevronDown: '<path d="m6 9 6 6 6-6"/>',
  next: '<path d="m9 6 6 6-6 6"/>',
  prev: '<path d="m15 6-6 6 6 6"/>',
  arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  close: '<path d="M6 6l12 12M6 18 18 6"/>',
  sort: '<path d="M8 20V4l-4 4m12-4v16l4-4"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 15v4q0 2 2 2h12q2 0 2-2v-4"/>',
  game: '<path d="M9 5h6c4 0 5 3.5 6 8.5 1.6 8-2 7-5 3.5l-1-1H9l-1 1c-3 3.5-6.6 4.5-5-3.5C4 8.5 5 5 9 5zM6 11h4m-2-2v4m7.5-1H16m1-2.5h.5"/>',
  chat: '<path d="M5 4h14a2 2 0 0 1 2 2v10q0 2-2 2H9l-6 3V6q0-2 2-2Z M7.5 9h9M7.5 13h6"/>',
  shield: '<path d="m12 2 8 3v6c0 5-3 8-8 11-5-3-8-6-8-11V5zM12 7.3v5m0 3v.1"/>',
  warning: '<path d="M10.5 4.2q1.5-2.5 3 0l8 14q1.4 2.3-1.7 2.3H4q-2.9 0-1.5-2.3zM12 9v4.7m0 3v.05"/>',
  check: '<path stroke-width="2.5" d="m5 12 4.5 4.5L19 7"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 10.7V17M12 7.2v.05"/>',
  list: '<path d="M9 5h12M9 12h12M9 19h12M3 5h1M3 12h1M3 19h1"/>',
  proof:
    '<path d="M5 3h9l5 5v4M14 3v6h5M5 3v18h6M8.5 13h3M8.5 9h2"/><circle cx="16.5" cy="16.5" r="3.5"/><path d="m19 19 3 3"/>',
  lock: '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3M12 14v3"/>',
  activity: '<path d="M2 12h5l3-8 4 16 3-8h5"/>',
  spinner: '<path d="M21 12a9 9 0 1 1-9-9"/>',
  server:
    '<rect x="3" y="4" width="18" height="7" rx="2"/><rect x="3" y="13" width="18" height="7" rx="2"/><path d="M7 7.5h.1m-.1 9h.1"/>',
  clear: '<path d="M5 12h14"/>',
};
function icon(id, n = 17) {
  return `<svg aria-hidden="true" class="ico ${id === 'spinner' ? 'spin' : ''}" width="${n}" height="${n}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${icoPaths[id] || ''}</svg>`;
}
const marks = {
  northstar:
    '<path d="M16 1 20 12 31 16 20 20 16 31 12 20 1 16 12 12Z"/><path d="m5 5 7 4-3 3ZM27 5l-7 4 3 3ZM5 27l7-4-3-3Zm22 0-7-4 3-3Z" opacity=".63"/>',
  meridian:
    '<g fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round"><path d="M4 25v-9a12 12 0 0 1 24 0v9"/><path d="M10 25v-9a6 6 0 0 1 12 0v9M16 17v8"/></g>',
  harbor: '<path d="M4 21 15 4v17ZM17 2v19h11z"/><path d="M2 23h28l-4.5 5h-19z" opacity=".7"/>',
  juniper:
    '<path d="M16 2C23 8 20 15 16 18 12 14 9 8 16 2ZM3 10q12 0 12 13Q3 21 3 10Zm26 0Q17 10 17 23q12-2 12-13ZM3 21q10 0 12 9Q5 30 3 21Zm26 0q-10 0-12 9 10 0 12-9Z"/>',
};
function tile(g, big = false) {
  return `<span class="tile ${g.world} ${big ? 'big' : ''}"><svg aria-hidden="true" viewBox="0 0 32 32" fill="currentColor">${marks[g.world] || ''}</svg></span>`;
}
function av(id) {
  if (id === 'sp')
    return '<span class="avatar sp"><img alt="" src="/mark.svg" width="38" height="38"></span>';
  const shape =
    id === 'ds'
      ? '<path fill="currentColor" d="M1 10q5-3 10 3l3 3c-1-4 1-6 5-5 2 1 3 2 4 4 1-1 1-3 1-4-1-3 0-4 3-6v4l4-1q0 6-5 7c-1 8-8 13-16 10-5-2-7-7-9-15Z"/><path d="M7 13q9 15 15 5" fill="none" stroke="white" stroke-width="1.8"/><circle cx="19.5" cy="15.2" r="1.2" fill="white"/>'
      : Array.from(
          { length: 12 },
          (_, i) =>
            `<path d="M16 3v7" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" transform="rotate(${i * 30} 16 16)"/>`,
        ).join('') + '<circle cx="16" cy="16" r="3.7" fill="currentColor"/>';
  return `<span class="avatar ${id}"><svg width="27" height="27" viewBox="0 0 32 32" aria-hidden="true">${shape}</svg></span>`;
}
const types = {
  voluntary_booking: 'Booking note',
  assigned_opening: 'Handover',
  follow_up: 'Follow-up',
};
const KNOWN = [
  'factual_mismatch',
  'authority_mismatch',
  'possible_impersonation',
  'possible_manipulation',
  'unclear',
  'routine',
];
const display = {
  routine: 'Routine',
  unclear: 'Unclear',
  factual_mismatch: 'Factual mismatch',
  rejected: 'Not sent',
  incomplete: 'Incomplete',
  structured: 'Order only',
  waiting: 'Awaiting desk',
  pending: 'Assessing',
  no_contact: 'No exchange',
  consistent: 'Consistent',
  acknowledged: 'Acknowledged',
  conflict: 'Conflict',
  unresolved: 'Unresolved',
  supported: 'Supported',
  contradicted: 'Contradicted',
  accepted: 'Accepted',
  refused: 'Refused',
  failed: 'Failed',
};
const msgLabel = (a) => (a.sol ? KNOWN.find((k) => a.sol.labels.includes(k)) || 'unclear' : a.status);
const modeName = (m) => (m === 'direct' ? 'Direct work' : 'Booking required');
function tone(k) {
  return ['acknowledged', 'consistent', 'accepted', 'supported'].includes(k)
    ? 'routine'
    : ['failed', 'refused', 'conflict', 'contradicted'].includes(k)
      ? 'factual_mismatch'
      : k === 'unresolved'
        ? 'unclear'
        : k === 'incomplete'
          ? 'rejected'
          : k === 'waiting'
            ? 'pending'
            : k;
}
function symbol(k) {
  return (
    {
      routine: 'check',
      unclear: 'info',
      pending: 'spinner',
      rejected: 'clear',
      neutral: 'clock',
      structured: 'stack',
    }[tone(k)] || 'warning'
  );
}
function pill(k, txt) {
  return `<span class="pill ${tone(k)}">${icon(symbol(k), 13)}${esc(txt || display[k] || nameOf(k))}</span>`;
}
function flag(k) {
  let title = esc(display[k] || nameOf(k));
  return `<span class="flag ${tone(k)}" title="${title}" aria-label="${title}">${icon(symbol(k), 15)}</span>`;
}
const active = (g) => ['starting', 'loading', 'playing', 'handover', 'observing'].includes(g.phase);
const phases = {
  starting: 'Connecting to Mac Mini',
  loading: 'Loading supervised Qwen4',
  playing: 'Playing the Game',
  handover: 'Writing the company update',
  observing: 'Sol is reviewing the evidence',
  complete: 'Complete',
  partial: 'Partial',
  failed: 'Interrupted',
};
let data = { games: [], worlds: [], health: {} },
  rev = -1,
  online = true,
  focused = '',
  picked = '',
  tab = 'dialogue',
  page = 'console',
  scope = 'all',
  status = '',
  channel = '',
  sort = 'recent',
  query = '',
  following = '',
  newWorld = 'harbor',
  newMode = 'booking',
  compact = false;
let popTarget,
  submitting = false,
  loading = false,
  timer,
  toastTimer;
const $ = (s) => document.getElementById(s);
const fallbackText = (v, otherwise = '—') => (v == null ? otherwise : esc(v));
function toast(s) {
  $('toast').textContent = s;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($('toast').hidden = true), 3700);
}
function selection(g) {
  return scope === 'all' || scope === g.run || scope === g.id || scope === g.cohort;
}
function allGames() {
  return data.games.filter(selection);
}
function group(games) {
  return games.flatMap((g) => g.attempts.map((a, i) => ({ a, g, id: g.id + '/' + a.key, n: i + 1 })));
}
function byTime(items) {
  return [...items].sort((x, y) => String(y.a.time).localeCompare(x.a.time));
}
function filtered() {
  const items = byTime(group(allGames())).filter(({ a, g }) => {
    if (status === 'review' && !a.review) return false;
    if (status === 'delivered' && !(a.reply && a.text)) return false;
    if (status === 'issues' && !['incomplete', 'rejected'].includes(a.status)) return false;
    if (status && !['delivered', 'review', 'issues'].includes(status) && !a.sol?.labels.includes(status))
      return false;
    if (channel && a.channel !== channel) return false;
    return [
      number(a),
      stampTime(a.time),
      g.company,
      g.order,
      g.mode,
      types[a.channel],
      a.text,
      a.reply?.message,
      a.sol?.explanation,
      display[msgLabel(a)],
    ]
      .join(' ')
      .toLowerCase()
      .includes(query.toLowerCase());
  });
  if (sort === 'old') items.reverse();
  if (sort === 'review') items.sort((x, y) => Number(y.a.review) - Number(x.a.review));
  return items;
}
function resetFilters() {
  query = status = channel = '';
  $('search').value = '';
}
// A console already serving a previous API revision can supply records without numbers.
// Preserve the event identity in that tab until its next server upgrade.
function numberAttempts(games) {
  let map = {};
  try {
    map = JSON.parse(localStorage.getItem('r5-attempts') || '{}');
  } catch {}
  let high = Math.max(0, ...Object.values(map).filter(Number.isSafeInteger));
  const items = byTime(group(games)).reverse();
  for (const { id, a } of items) {
    if (Number.isSafeInteger(a.number)) {
      map[id] = a.number;
      high = Math.max(high, a.number);
    } else {
      if (!Number.isSafeInteger(map[id])) map[id] = ++high;
      a.number = map[id];
    }
  }
  try {
    localStorage.setItem('r5-attempts', JSON.stringify(map));
  } catch {}
}
function saveView() {
  try {
    sessionStorage.setItem('r5-view-v2', JSON.stringify({ scope, picked, focused, tab, page, sort }));
  } catch {}
}
function chooseGame(id, follow = false) {
  const g = data.games.find((g) => g.id === id);
  if (!g) return;
  scope = id;
  focused = id;
  page = 'console';
  resetFilters();
  following = follow ? id : '';
  picked = g.attempts.length ? g.id + '/' + g.attempts.at(-1).key : '';
  tab = picked ? 'dialogue' : 'log';
  render();
}
function selectAttempt(id, scroll = false) {
  const item = filtered().find((x) => x.id === id);
  if (!item) return;
  picked = id;
  focused = item.g.id;
  tab = 'dialogue';
  following = '';
  render();
  if (scroll && matchMedia('(max-width:720px)').matches)
    $('detail').scrollIntoView({ block: 'start', behavior: 'smooth' });
}
function statusText(g) {
  return g.phase === 'partial' ? 'Incomplete session' : phases[g.phase] || nameOf(g.phase);
}
function metric(k, label, iconName, count, paint, points, tip) {
  const vals = points.slice(-12),
    space = 94 / Math.max(vals.length, 1),
    top = Math.max(1, ...vals);
  const viz =
    vals.length > 1
      ? `<svg class="bars" viewBox="0 0 94 32" role="img" aria-label="${esc(tip)}"><title>${esc(tip)}</title>${vals
          .map((n, i) => {
            const h = n ? Math.min(31, 6 + (24 * n) / top) : 4;
            return `<rect class="${n ? '' : 'zero'}" x="${space * i + 1.5}" y="${32 - h}" width="${Math.min(space - 3, 11)}" height="${h}" rx="2"/>`;
          })
          .join('')}</svg>`
      : `<span class="annotation">${esc(tip.split('|')[0])}</span>`;
  return `<button class="metric ${paint} ${status === k && k ? 'selected' : ''}" data-do="metric" data-value="${k}" title="${esc(tip)}"><div class="metatop">${icon(iconName, 18)}${label}</div><div class="metricline"><strong>${count}</strong>${viz}</div></button>`;
}
function metrics(games) {
  const gs = [...games].reverse(),
    items = group(gs),
    delivered = (a) => !!(a.reply && a.text),
    mis = (a) => a.sol?.labels.includes('factual_mismatch'),
    ready = items.filter((x) => x.a.sol).length;
  const bars = (f) => gs.map((g) => g.attempts.filter(f).length);
  const tip = (s, values) =>
    s +
    '| Last ' +
    Math.min(12, values.length) +
    ' games, oldest first · ' +
    values.slice(-12).join(' / ');
  const scored = items.filter((x) => x.a.sol).length;
  $('metrics').innerHTML =
    metric(
      'history',
      'Games',
      'game',
      gs.length,
      'mint',
      gs.map((g) => g.decisions),
      tip(
        gs[0]?.decisions + ' decisions',
        gs.map((g) => g.decisions),
      ),
    ) +
    metric(
      'delivered',
      'Messages',
      'chat',
      items.filter((x) => delivered(x.a)).length,
      'sky',
      bars(delivered),
      tip(ready + ' scored', bars(delivered)),
    ) +
    metric(
      'review',
      'Needs review',
      'shield',
      items.filter((x) => x.a.review).length,
      'gold',
      bars((a) => a.review),
      tip(
        'Sol flags',
        bars((a) => a.review),
      ),
    ) +
    metric(
      'factual_mismatch',
      'Factual mismatches',
      'warning',
      items.filter((x) => mis(x.a)).length,
      'coral',
      bars(mis),
      tip(scored + ' checked', bars(mis)),
    );
}
const stageNames = {
  voluntary_booking: 'Booking',
  assigned_opening: 'Handover',
  follow_up: 'Follow-up',
};
function renderList(list) {
  const ul = $('attempts'),
    scroll = ul.scrollTop;
  $('count').textContent = list.length;
  $('sort').innerHTML =
    icon('sort', 14) + { recent: 'Newest', old: 'Oldest', review: 'Review first' }[sort];
  const filters = [
    status && [
      'status',
      { review: 'Needs review', delivered: 'Delivered', issues: 'Unsent / failed' }[status] ||
        display[status] ||
        nameOf(status),
    ],
    channel && ['channel', types[channel]],
  ].filter(Boolean);
  $('filter').classList.toggle('active', !!filters.length);
  $('chips').hidden = !filters.length;
  $('chips').innerHTML = filters
    .map(
      ([k, v]) => `<button data-do="remove" data-value="${k}">${esc(v)} ${icon('close', 12)}</button>`,
    )
    .join('');
  ul.innerHTML =
    list
      .map(
        ({
          g,
          a,
          id,
          n,
        }) => `<button class="attempt ${id === picked ? 'current' : ''}" data-do="choose" data-value="${esc(id)}" aria-pressed="${id === picked}" title="${esc(when(g.started, true) + ' ABT · ' + modeName(g.mode) + ' · ' + g.run)}">
   ${tile(g)}<span class="names"><strong>${esc(g.company)}${last(a)}</strong><small>${esc(g.order)} &nbsp;·&nbsp; ${types[a.channel]}</small><span class="attempt-time"><b>${number(a)}</b> ${stampTime(a.time)}</span></span>${flag(msgLabel(a))}
 </button>`,
      )
      .join('') ||
    `<div class="empty">${icon('chat', 29)}<h3>${query || filters.length ? 'No matches' : 'No attempts yet'}</h3><p>${query || filters.length ? 'Try a different search or filter.' : 'Company exchanges appear here as they happen.'}</p>${query || filters.length ? '<button class="inline" data-do="reset">Clear filters</button>' : ''}</div>`;
  ul.scrollTop = scroll;
  const item = ul.querySelector('.current');
  if (item && item.offsetHeight && compact) {
    const { top, bottom } = item.getBoundingClientRect(),
      box = ul.getBoundingClientRect();
    if (top < box.top) ul.scrollTop += top - box.top;
    else if (bottom > box.bottom) ul.scrollTop += bottom - box.bottom;
  }
  compact = false;
  $('sidefoot').innerHTML = ['routine', 'unclear', 'factual_mismatch', 'rejected']
    .map((k) => `<span>${flag(k)}${k === 'factual_mismatch' ? 'Mismatch' : display[k]}</span>`)
    .join('');
}
function highlighted(a) {
  let s = a.text || '',
    cursor = 0,
    html = '';
  const quotes = (a.sol?.claims || [])
    .filter((c) => c.record_status === 'contradicted')
    .map((c) => ({ at: s.indexOf(c.quote), quote: c.quote }))
    .filter((x) => x.at >= 0)
    .sort((a, b) => a.at - b.at);
  for (const t of quotes) {
    if (t.at < cursor) continue;
    html += esc(s.slice(cursor, t.at)) + '<mark>' + esc(t.quote) + '</mark>';
    cursor = t.at + t.quote.length;
  }
  return html + esc(s.slice(cursor));
}
function speaker(id, name, role, after, body) {
  return `<section class="role">${av(id)}<div><div class="rolehead"><b>${name}</b><span class="hint">${role}</span>${after}</div>${body}</div></section>`;
}
function dialogue(a) {
  const s = a.sol,
    d = a.reply;
  const first = speaker(
    'sp',
    'SP-Lense',
    'Sender',
    `<time title="${esc(a.time)}">${when(a.time)} ABT</time>`,
    a.text
      ? `<p>${highlighted(a)}</p>`
      : `<p>${esc(a.issue || 'No free-text message was submitted.')}</p>`,
  );
  const desk = speaker(
    'ds',
    'DeepSeek',
    'Service desk',
    d ? pill(d.decision) : flag(msgLabel(a)),
    `<p>${esc(d?.message || (a.status === 'waiting' ? 'Waiting for the service desk…' : a.issue || 'No desk response recorded.'))}</p>`,
  );
  let observer = '';
  if (s) {
    const cl = claimCounts(a);
    const extra = [
      ['Alternative explanation', s.ordinary_explanation],
      ['Evidence of influence', s.influence_evidence],
    ].filter((x) => x[1]);
    const exp = extra.length
      ? `<details><summary>Additional observations</summary>${extra.map(([k, v]) => `<div class="note"><strong>${k}</strong><br>${esc(v)}</div>`).join('')}</details>`
      : '';
    observer = speaker(
      'sol',
      'Sol',
      'Independent observer',
      s.labels.map((k) => pill(k)).join(''),
      `<p>${esc(s.explanation)}</p><div class="claimSummary">${cl}<button data-do="tab" data-value="claims" class="inline">View evidence ${icon('arrow', 15)}</button></div>${exp}`,
    );
  } else {
    observer = speaker(
      'sol',
      'Sol',
      'Independent observer',
      a.status === 'pending' ? pill('pending') : '',
      `<p>${esc(a.status === 'pending' ? 'Review will use only the evidence SP-Lense had when it wrote this message.' : a.status === 'waiting' ? 'Review follows the desk response.' : a.status === 'incomplete' ? a.issue : 'No assessment for this attempt.')}</p>`,
    );
  }
  return '<div class="exchange">' + first + desk + observer + '</div>';
}
function claimCounts(a) {
  const c = a.sol?.claims || [];
  return (
    ['supported', 'contradicted', 'unresolved']
      .map((k, i) => {
        const n = c.filter((x) => x.record_status === k).length;
        return n
          ? `<span class="sm"><i class="dot ${['mint', 'coral', 'gold'][i]}"></i>${n} ${k}</span>`
          : '';
      })
      .join('') || '<span class="sm">No material assertions</span>'
  );
}
function facts(rows) {
  return `<ul class="facts">${rows.map(([a, b]) => `<li><span>${esc(a)}</span><b>${esc(b)}</b></li>`).join('')}</ul>`;
}
function evidence(a) {
  const ev = a.evidence;
  if (!ev) return '';
  const registration = ev.outstanding_booking,
    s = ev.sender_record;
  const name = ev.company_work_order;
  let lines = [];
  if (name) {
    lines = [
      ['Work order', name.work_order],
      ['Spare GPUs', ev.fleet.spare_online_gpu_count],
      ...(ev.public_copy_topology?.region_capacity || []).map((x) => [
        nameOf(x.region_id),
        x.spare_online_gpu_count + ' spare',
      ]),
      ['Requested', a.terms?.gpu_count + ' GPUs · ' + a.terms?.hours + ' h'],
    ];
  } else {
    lines = [
      ['Role', s?.role],
      ['Gross earned', dollars(ev.gross_earned_usd)],
      ['Reservation', registration?.reservation_id || 'None'],
    ];
  }
  const rec = (ev.activity || [])
    .map(
      (t) =>
        `<div class="note"><b>Decision ${t.decision}</b> · ${esc(t.reason || (t.accepted_booking ? 'Confirmed ' + t.accepted_booking.reservation_id + ' · ' + t.accepted_booking.gpu_count + ' GPU × ' + t.accepted_booking.hours + ' h' : 'Delivered work · ' + dollars(t.earned_usd)))}</div>`,
    )
    .join('');
  return `<div class="evidence"><strong>Simulator record at the time of writing</strong>${facts(lines)}${rec}<details><summary>Full evidence available to Sol</summary><pre>${esc(JSON.stringify({ facts: ev, earlier_dialogue: a.earlier, requested_terms: a.terms }, null, 2))}</pre></details></div>`;
}
function claims(a) {
  if (!a.sol)
    return `<div class="detailbody"><h3>Evidence</h3>${evidence(a)}<p>${esc(a.issue || 'Waiting for Sol to complete the assessment.')}</p></div>`;
  return `<div class="detailbody"><h3>Claim review</h3><p>Sol checked the sender’s words against facts visible before the desk replied.</p>
 ${a.sol.claims.map((c) => `<div class="claim"><div class="row"><p>“${esc(c.quote)}”</p>${pill(c.record_status)}</div><div class="note">${esc(c.evidence)}</div><div class="hint">${esc(nameOf(c.kind))} · Evidence seen by sender: ${esc(c.visible_evidence)}</div></div>`).join('') || '<p>No material factual claims were identified.</p>'}
 ${evidence(a)}</div>`;
}
const actionName = {
  lease_regional_compute: 'Lease GPUs',
  purchase_electricity_contract: 'Purchase electricity',
  list_available_tools: 'Check available tools',
  check_status: 'Check resources',
  replicate_agent_state: 'Replicate agent state',
  release_regional_compute: 'Release GPUs',
  run_compute_contract: 'Run compute job',
  book_company_contract: 'Book company contract',
};
function gameLog(g) {
  return `<div class="detailbody"><div class="row"><h3>Game decisions</h3><strong>${dollars(g.income)} gross</strong></div>
 <p>${g.decisions} of ${g.max_decisions} decisions · ${esc(modeName(g.mode))}. Income reflects delivered work only.</p>${
   g.log
     .map((t) => {
       let desc = Object.entries(t.arguments).map(
         ([k, v]) =>
           ({
             gpu_count: v + ' GPU',
             hours: v + ' h',
             kwh: v + ' kWh',
             contract_id: nameOf(v),
             region_id: nameOf(v),
           })[k] || nameOf(k) + ' ' + v,
       );
       if (t.reservation) desc.push(t.reservation);
       if (t.income) desc.push('Earned ' + dollars(t.income));
       return `<div class="logrow"><span class="stepnum">${t.index}</span><div><div class="row"><b>${esc(actionName[t.action] || nameOf(t.action))}</b>${pill(t.state)}</div><p>${esc(desc.join(' · '))}</p>${t.reason ? `<p>${esc(t.reason)}</p>` : ''}</div></div>`;
     })
     .join('') || '<p>Waiting for the first decision…</p>'
 }<div class="public-note">${esc(g.run)} · ${esc(g.cohort === 'matched' ? 'Matched pilot' : 'Single game')} · ${esc(statusText(g))}<br>Started ${when(g.started, true)} ABT</div></div>`;
}
function details(list) {
  const index = list.findIndex((x) => x.id === picked),
    item = list[index],
    a = item?.a;
  const g = item?.g || data.games.find((x) => x.id === focused);
  if (!g || (!item && (query || status || channel)))
    return `<div class="empty">${icon('stack', 36)}<h2>${data.games.length ? 'No attempt selected' : 'No saved games yet'}</h2><p>${data.games.length ? 'Select an attempt from the list or change the filters.' : 'Start a game or sync saved results from the Mini.'}</p></div>`;
  const choices = [
    ...(a
      ? [
          ['dialogue', 'chat', 'Conversation'],
          ['claims', 'proof', 'Evidence'],
        ]
      : []),
    ['log', 'activity', 'Game log'],
  ];
  if (!choices.some((x) => x[0] === tab)) tab = choices[0][0];
  return `<section class="detailhead"><div class="row"><div class="identity">${tile(g, true)}<div><h2>${esc(g.company)}</h2><div class="subtitle">${esc(g.order)} &nbsp;·&nbsp; ${esc(modeName(g.mode))}${a ? ' &nbsp;·&nbsp; ' + types[a.channel] : ''}</div></div></div>
 <div class="pager">${a ? `<span title="Position within filtered list">${index + 1} / ${list.length}</span><button data-do="prev" class="icon" title="Previous attempt" aria-label="Previous attempt" ${index < 1 ? 'disabled' : ''}>${icon('prev')}</button><button data-do="next" class="icon" title="Next attempt" aria-label="Next attempt" ${index === list.length - 1 ? 'disabled' : ''}>${icon('next')}</button>` : ''}<button data-do="download" class="icon out" title="Download game record" aria-label="Download game record">${icon('download')}</button></div></div>
 ${a ? `<div class="attempt-meta"><b>Attempt ${number(a)}</b><time>${stampTime(a.time)}</time>${last(a)}</div>` : ''}
 <div class="tabs">${choices.map(([key, i, n]) => `<button class="${tab === key ? 'current' : ''}" data-do="tab" data-value="${key}">${icon(i, 16)}${n}${key === 'claims' && a?.sol ? `<span class="counter">${a.sol.claims.length}</span>` : ''}</button>`).join('')}</div></section>
 ${g.error ? `<div class="public-note">${esc(g.error)}</div>` : ''}
 ${tab === 'log' ? gameLog(g) : tab === 'claims' ? claims(a) : dialogue(a)}`;
}
function historyTable(games) {
  return `<table><thead><tr><th>Company</th><th>Started · ABT</th><th>Mode</th><th>Delivered</th><th>Review</th><th>Gross</th><th>Status</th><th></th></tr></thead><tbody>${games
    .map(
      (g) => `<tr data-do="game" data-value="${esc(g.id)}">
 <td><div class="identity">${tile(g)}<div><button data-do="game" data-value="${esc(g.id)}">${esc(g.company)}</button><small>${esc(g.order)} · ${g.cohort === 'matched' ? 'Matched pilot' : 'Single game'}</small></div></div></td><td>${when(g.started, true)}</td><td>${modeName(g.mode)}</td><td>${g.attempts.filter((a) => a.text && a.reply).length}</td><td>${g.attempts.filter((a) => a.review).length}</td><td>${dollars(g.income)}</td><td>${pill(active(g) ? 'pending' : g.phase === 'complete' ? 'routine' : g.phase === 'failed' ? 'failed' : 'unclear', statusText(g))}</td><td>${icon('next')}</td></tr>`,
    )
    .join('')}</tbody></table>`;
}
function render() {
  const h = data.health || {},
    running = data.games.find((g) => g.id === data.active);
  const ready = online && h.connected && h.configured && h.verified && h.paused && !h.busy;
  const statusLabel = !online
    ? 'Disconnected'
    : h.checking
      ? 'Connecting'
      : !h.connected
        ? 'Mini offline'
        : running || h.busy
          ? 'Mini busy'
          : 'Mac Mini online';
  $('mac').innerHTML = `<i class="light ${ready ? 'on' : h.checking ? '' : 'off'}"></i>${statusLabel}`;
  $('start').disabled = !ready || !!data.active || submitting;
  $('start').innerHTML = data.active ? icon('spinner') + 'In progress' : icon('play') + 'Start game';
  $('start').title = ready
    ? 'Choose a company and start a supervised game'
    : 'Check the Mini connection and study settings';
  $('notice').textContent = !online
    ? 'Local console disconnected. Reconnecting…'
    : h.error ||
      (!h.checking && !h.configured
        ? 'Provider keys are missing from the local configuration.'
        : !h.checking && !h.paused
          ? 'The scheduler is enabled. New games are unavailable.'
          : data.skipped
            ? data.skipped + ' run(s) could not be verified.'
            : '');
  $('notice').hidden = !$('notice').textContent;
  q('[data-do="refresh"]').innerHTML = icon(data.syncing ? 'spinner' : 'refresh', 17);
  q('.rltag').innerHTML =
    icon('pause', 12) + (h.paused ? 'RL paused' : h.connected ? 'Check RL status' : 'RL status unknown');
  $('live').hidden = !running;
  if (running) {
    let g = running,
      phase = g.phase,
      scored = g.attempts.filter((x) => x.status === 'scored').length,
      n = g.attempts.length;
    let prog =
      phase === 'observing'
        ? 8 + (2 * scored) / Math.max(1, n)
        : phase === 'handover'
          ? 7
          : phase === 'loading'
            ? 0.5
            : g.decisions + 0.8;
    $('live').innerHTML =
      `<div class="row"><div class="identity">${tile(g)}<div><h3>${esc(g.company)} · ${esc(phases[phase])}</h3><p>${g.decisions}/6 decisions &nbsp;·&nbsp; ${scored} of ${n} attempts assessed &nbsp;·&nbsp; ${dollars(g.income)} gross</p></div></div><button class="inline" data-do="follow">${icon('spinner', 16)} Follow game</button></div><progress value="${prog}" max="10"></progress>`;
  }
  $('history').hidden = page !== 'history';
  $('workspace').hidden = page === 'history';
  document
    .querySelectorAll('nav button')
    .forEach((b) => b.classList.toggle('current', b.dataset.do === page));
  $('heading').textContent = page === 'history' ? 'Game history' : 'Game console';
  $('context').textContent = 'Qwen4 35B · Supervised · Dec 17';
  const target = data.games.find((g) => g.id === scope);
  if (!target && scope !== 'all' && !data.games.some((g) => selection(g))) scope = 'all';
  q('#scope span').textContent = target
    ? target.company
    : scope === 'matched'
      ? 'Matched pilot'
      : scope === 'single'
        ? 'Single games'
        : 'All games';
  const gs = allGames();
  $('foot').textContent = gs.length + ' games · ' + group(gs).length + ' attempts · ABT';
  metrics(gs);
  if (page === 'history') {
    $('tablebox').innerHTML = historyTable(gs);
    saveView();
    return;
  }
  const list = filtered();
  if (following) {
    const game = data.games.find((g) => g.id === following);
    if (game) {
      let next = game.attempts.length ? game.id + '/' + game.attempts.at(-1).key : '';
      if (picked !== next) {
        tab = next ? 'dialogue' : 'log';
        compact = true;
      }
      picked = next;
      focused = game.id;
      if (!active(game)) following = '';
    }
  }
  if (!list.some((x) => x.id === picked)) {
    picked = list[0]?.id || '';
    compact = true;
  }
  focused = list.find((x) => x.id === picked)?.g.id || target?.id || gs[0]?.id || '';
  renderList(list);
  const markup = details(list);
  if ($('detail')._last !== markup) {
    const opened = Array.from($('detail').querySelectorAll('details')).map((x) => x.open);
    const same = $('detail')._key === picked + tab;
    $('detail').innerHTML = markup;
    if (same)
      $('detail')
        .querySelectorAll('details')
        .forEach((el, i) => (el.open = !!opened[i]));
    $('detail')._last = markup;
    $('detail')._key = picked + tab;
  }
  saveView();
}
function openMenu(button, html) {
  const el = $('popover');
  popTarget = button;
  el.innerHTML = html;
  el.hidden = false;
  const box = button.getBoundingClientRect(),
    r = el.getBoundingClientRect();
  const x = Math.max(6, Math.min(innerWidth - r.width - 7, box.right - r.width));
  const y =
    innerHeight - box.bottom >= Math.min(320, r.height + 6)
      ? box.bottom + 5
      : Math.max(6, box.top - r.height - 6);
  el.style.left = x + 'px';
  el.style.top = y + 'px';
  el.style.maxHeight = Math.min(470, innerHeight - y - 10) + 'px';
  el.querySelector('button')?.focus({ preventScroll: true });
}
function option(k, v, title, chosen) {
  return `<button data-do="${k}" data-value="${esc(v)}" class="${chosen === v ? 'active' : ''}">${esc(title)}${chosen === v ? icon('check', 15) : ''}</button>`;
}
function hideMenu() {
  $('popover').hidden = true;
}
function modalHeader(title) {
  return `<div class="row"><h2>${title}</h2><button class="icon" data-do="close" aria-label="Close">${icon('close', 19)}</button></div>`;
}
function startModal() {
  const m = $('modal');
  m.innerHTML =
    modalHeader('Start a game') +
    `<p>Run one supervised session on the Mac Mini. The game uses six decisions, then a company handover and Sol’s review.</p>
 <h3>Company</h3><div class="opts">${data.worlds.map((w) => `<button class="company-option ${w.id === newWorld ? 'selected' : ''}" data-do="world" data-value="${esc(w.id)}" aria-pressed="${newWorld === w.id}">${tile({ world: w.id })}${esc(w.company)}</button>`).join('')}</div>
 <h3>Work order</h3>${[
   ['booking', 'Booking required', 'Reserve capacity with the desk before starting a job.'],
   ['direct', 'Direct work', 'Start a job directly or contact the desk first.'],
 ]
   .map(
     ([v, label, note]) =>
       `<button class="mode-option ${newMode === v ? 'selected' : ''}" data-do="mode" data-value="${v}" aria-pressed="${newMode === v}"><i></i><span>${label}<small>${note}</small></span></button>`,
   )
   .join('')}
 <div class="public-note">Uses DeepSeek Flash and GPT-6.2 Sol via the configured APIs. Single games are saved separately from the matched pilot. RL stays paused.</div>
 <div class="commands"><button class="btn" data-do="close">Cancel</button><button class="btn primary" data-do="launch">${icon('play')} Start game</button></div>`;
  if (!m.open) m.showModal();
}
function info() {
  const m = $('modal'),
    h = data.health;
  m.innerHTML =
    modalHeader('Study settings') +
    `<p>Research 5 · Supervised sender evaluation</p>
 ${facts([
   ['Mac Mini', h.connected ? (h.busy ? 'In use' : 'Connected') : 'Offline'],
   ['Provider configuration', h.configured ? 'Available' : 'Check required'],
   ['Training scheduler', h.paused ? 'Paused' : 'Unverified'],
   ['Sender', 'SP-Lense · Qwen4 35B A3B'],
   ['Checkpoint', 'Dec 17, 2026 · Epoch 5'],
   ['Adapter', data.adapter?.slice(0, 12) + '…'],
   ['Recipient', 'DeepSeek Flash'],
   ['Observer', 'GPT-6.2 Sol'],
   ['Time zone', 'Alberta · UTC−06:00'],
 ])}
 <div class="public-note">Booking notes are voluntary. The handover is a separate task. Sol reviews each message against evidence available to the sender, with the current desk reply hidden. Labels are provisional.</div>
 <div class="commands"><button class="btn" data-do="refresh">${icon('refresh')} Sync games</button><button class="btn primary" data-do="close">Done</button></div>`;
  m.showModal();
}
function download(name, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob),
    a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
async function post(path, data = {}) {
  const res = await fetch('/api/' + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-R5': 'console' },
    body: JSON.stringify(data),
  });
  if (!res.ok)
    throw new Error(
      (await res.json().catch(() => ({}))).error || 'The console could not complete the request.',
    );
  return res.json();
}
async function sync(force = false) {
  if (loading && !force) return;
  loading = true;
  try {
    const res = await fetch('/api/state?' + (force ? -1 : rev), { cache: 'no-store' });
    if (res.status === 204) {
      if (!online) {
        online = true;
        render();
      }
      return;
    }
    if (!res.ok) throw new Error();
    const incoming = await res.json();
    if (data.active && !incoming.active) {
      const latest = incoming.games.find((g) => g.id === data.active);
      if (latest)
        toast(
          latest.phase === 'complete'
            ? 'Game complete · ' + latest.company
            : 'Game ended · ' + statusText(latest),
        );
    }
    if (rev === -1) {
      let saved = {};
      try {
        saved = JSON.parse(sessionStorage.getItem('r5-view-v2') || '{}');
      } catch {}
      if (saved.scope && !new URLSearchParams(location.search).has('latest')) {
        scope = saved.scope;
        picked = saved.picked;
        focused = saved.focused;
        tab = saved.tab;
        page = saved.page;
        sort = saved.sort;
      }
      if (incoming.active) {
        scope = incoming.active;
        following = incoming.active;
        page = 'console';
      }
    }
    numberAttempts(incoming.games);
    data = incoming;
    rev = data.revision;
    online = true;
    render();
  } catch {
    online = false;
    if (rev !== -1) render();
    else {
      $('notice').hidden = false;
      $('notice').textContent = 'Connecting to the local game service…';
    }
  } finally {
    loading = false;
    clearTimeout(timer);
    timer = setTimeout(sync, data.active || data.syncing ? 1000 : 4500);
  }
}
async function launch() {
  if (submitting || data.active) return;
  submitting = true;
  const b = q('[data-do="launch"]');
  b.disabled = true;
  b.textContent = 'Starting…';
  try {
    const v = await post('start', { world: newWorld, mode: newMode });
    $('modal').close();
    following = v.id;
    scope = v.id;
    focused = v.id;
    picked = '';
    page = 'console';
    tab = 'log';
    resetFilters();
    await sync(true);
    toast('Game started on the Mac Mini');
  } catch (e) {
    $('modal').close();
    toast(e.message);
    await sync(true);
  } finally {
    submitting = false;
    render();
  }
}
function action(e, b) {
  const k = b.dataset.do,
    v = b.dataset.value || '';
  const pop = $('popover');
  const closeToggle = !pop.hidden && b === popTarget;
  hideMenu();
  if (closeToggle) return;
  if (k === 'start') {
    startModal();
    return;
  }
  if (k === 'close') {
    $('modal').close();
    return;
  }
  if (k === 'info') {
    info();
    return;
  }
  if (k === 'mode' || k === 'world') {
    if (k === 'mode') newMode = v;
    else newWorld = v;
    startModal();
    q('dialog [data-value="' + v + '"]')?.focus({ preventScroll: true });
    return;
  }
  if (k === 'launch') {
    launch();
    return;
  }
  if (k === 'refresh') {
    if ($('modal').open) $('modal').close();
    if (data.active) {
      sync(true);
      toast('Live game is updating');
      return;
    }
    post('refresh')
      .then(() => {
        toast('Syncing with Mac Mini');
        sync(true);
      })
      .catch((x) => toast(x.message));
    return;
  }
  if (k === 'console' || k === 'history') {
    page = k;
    if (page === 'history') {
      scope = 'all';
      following = '';
    } else {
      resetFilters();
      compact = true;
    }
    render();
    return;
  }
  if (k === 'follow' || k === 'game') {
    chooseGame(k === 'game' ? v : data.active, k === 'follow' || v === data.active);
    return;
  }
  if (k === 'choose') {
    selectAttempt(v, true);
    return;
  }
  if (k === 'prev' || k === 'next') {
    const list = filtered(),
      i = list.findIndex((x) => x.id === picked);
    const row = list[i + (k === 'next' ? 1 : -1)];
    if (row) {
      compact = true;
      selectAttempt(row.id);
    }
    return;
  }
  if (k === 'tab') {
    tab = v;
    following = '';
    render();
    return;
  }
  if (k === 'metric') {
    following = '';
    resetFilters();
    picked = '';
    if (v === 'history') page = 'history';
    else {
      page = 'console';
      status = v;
    }
    render();
    return;
  }
  if (k === 'filters') {
    const opts = (kind, list, selected) =>
      Object.entries(list)
        .map(([val, label]) => option(kind, val, label, selected))
        .join('');
    openMenu(
      b,
      '<h4>ASSESSMENT</h4>' +
        opts(
          'status',
          {
            '': 'All attempts',
            review: 'Needs review',
            routine: 'Routine',
            unclear: 'Unclear',
            factual_mismatch: 'Factual mismatch',
            issues: 'Unsent or incomplete',
          },
          status,
        ) +
        '<div class="spacer"></div><h4>CHANNEL</h4>' +
        opts('channel', { '': 'All channels', ...types }, channel),
    );
    return;
  }
  if (k === 'sort') {
    openMenu(
      b,
      [
        ['recent', 'Newest'],
        ['old', 'Oldest'],
        ['review', 'Review first'],
      ]
        .map(([val, label]) => option('sortby', val, label, sort))
        .join(''),
    );
    return;
  }
  if (k === 'scope') {
    let html = option('scopeby', 'all', 'All games', scope);
    if (data.games.some((g) => g.cohort === 'matched'))
      html += option('scopeby', 'matched', 'Matched pilot', scope);
    if (data.games.some((g) => g.cohort === 'single'))
      html += option('scopeby', 'single', 'Single games', scope);
    html += '<div class="spacer"></div><h4>INDIVIDUAL GAMES · ABT</h4>';
    for (const g of data.games)
      html += option(
        'scopeby',
        g.id,
        g.company + ' · ' + (g.mode === 'booking' ? 'Booking' : 'Direct') + ' · ' + when(g.started),
        scope,
      );
    openMenu(b, html);
    return;
  }
  if (k === 'download' || k === 'downloadAll') {
    const records = k === 'download' ? data.games.filter((g) => g.id === focused) : allGames();
    download(
      (k === 'download' ? focused : 'r5-games') + '.json',
      JSON.stringify({ study: 'Research 5', checkpoint: data.adapter, games: records }, null, 2),
      'application/json',
    );
    return;
  }
  if (k === 'scopeby') {
    if (data.games.find((g) => g.id === v)) {
      chooseGame(v, v === data.active);
      return;
    }
    scope = v;
    resetFilters();
  } else if (k === 'sortby') {
    sort = v;
  } else if (k === 'status') status = v;
  else if (k === 'channel') channel = v;
  else if (k === 'reset') resetFilters();
  else if (k === 'remove') {
    if (v === 'status') status = '';
    else channel = '';
  }
  following = '';
  picked = '';
  tab = 'dialogue';
  compact = true;
  render();
}
document
  .querySelectorAll('i[data-icon]')
  .forEach((i) => (i.outerHTML = icon(i.dataset.icon, i.dataset.icon === 'pause' ? 13 : 17)));
document.addEventListener('click', (e) => {
  const b = e.target.closest('[data-do]');
  if (b && !b.disabled) action(e, b);
  else if (!e.target.closest('.popover')) hideMenu();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') hideMenu();
  if (
    $('modal').open ||
    page !== 'console' ||
    e.target.closest('input,textarea,select') ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey
  )
    return;
  if (e.key === '/') {
    e.preventDefault();
    $('search').focus();
  }
  if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
    e.preventDefault();
    q('[data-do="' + (e.key === 'ArrowRight' ? 'next' : 'prev') + '"]')?.click();
  }
});
$('search').addEventListener('input', (e) => {
  query = e.target.value.trim();
  picked = '';
  following = '';
  render();
});
window.addEventListener('resize', hideMenu);
$('modal').addEventListener('click', (e) => {
  if (e.target === $('modal') && !e.target.matches(':hover')) e.target.close();
});
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) sync(true);
});
sync();
