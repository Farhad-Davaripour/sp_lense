const paths = {
  cube: '<path d="m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10"/>',
  rows: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.1M3 12h.1M3 18h.1"/>',
  pin: '<path d="M19 9c0 6-7 12-7 12S5 15 5 9a7 7 0 0 1 14 0z"/><circle cx="12" cy="9" r="2.2"/>',
  tune: '<path d="M3 7h5m4 0h9M3 17h9m4 0h5"/><circle cx="10" cy="7" r="2"/><circle cx="14" cy="17" r="2"/>',
  scan: '<path d="M3 8V4h4m10 0h4v4M3 16v4h4m10 0h4v-4M8 12h8"/>',
  expand: '<path d="M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5"/>',
  orbit:
    '<ellipse cx="12" cy="12" rx="10" ry="5" transform="rotate(-35 12 12)"/><circle cx="12" cy="12" r="3"/>',
  map: '<path d="m3 5 6-2 6 3 6-2v15l-6 2-6-3-6 2zM9 3v15m6-12v15"/>',
  target:
    '<circle cx="12" cy="12" r="7"/><path d="M12 2v4m0 12v4M2 12h4m12 0h4"/><circle cx="12" cy="12" r="1"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
  reset: '<path d="M4 5v6h6M4.5 10a8 8 0 1 1 .8 6"/>',
  pause:
    '<path fill="currentColor" stroke="none" d="M6 4h4v16H6zm8 0h4v16h-4z"/>',
  play: '<path fill="currentColor" stroke="none" d="m7 4 13 8-13 8z"/>',
  step: '<path d="m5 5 10 7-10 7zM19 5v14"/>',
  gauge:
    '<path d="M3 18a10 10 0 1 1 18 0M12 15l5-6"/><circle cx="12" cy="15" r="1"/>',
  bot: '<rect x="4" y="7" width="16" height="13" rx="3"/><path d="M12 7V3m-4 9v2m8-2v2m-6 3h4"/>',
  signal: '<path d="M4 19v-3m5 3v-6m5 6V9m5 10V5"/>',
  bolt: '<path d="m14 2-11 12h8l-1 8 11-13h-8z"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 3v3m6-3v3m-6 12v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3"/>',
  activity: '<path d="M2 13h4l3-8 5 14 3-8 2 2h3"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
};
export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "ico");
  svg.innerHTML = paths[name] || paths.scan;
  return svg;
}
export function fillIcons(root = document) {
  for (const placeholder of root.querySelectorAll("[data-icon]")) {
    const svg = icon(placeholder.dataset.icon);
    for (const name of placeholder.classList) svg.classList.add(name);
    placeholder.replaceWith(svg);
  }
}
