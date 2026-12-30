(() => {
  'use strict';

  const $ = selector => document.querySelector(selector);
  const blue = '#214fed', gray = '#9aa9c4', orange = '#e78248';
  const ink = '#12203b', muted = '#50617a';
  const methods = ['Instruct', 'Thinking', 'GAP'];

  // Camera-ready Tables 2, 3 and 4. Keep the reported means at full display precision.
  const objects = [
    ['Instruct', 92.4, 83.8, 93.1, 88.4, 87.9, 72.7, 88.7],
    ['MFCD',     87.4, 88.1, 87.3, 87.7, 87.7, 72.0, 87.3],
    ['M3ID',     81.5, 88.0, 80.0, 84.0, 84.6, 65.3, 83.3],
    ['ICD',      79.0, 87.9, 76.7, 82.3, 83.3, 64.3, 64.0],
    ['MaskCD',   86.3, 83.9, 86.7, 85.3, 85.1, 73.3, 78.7],
    ['GAP',      89.4, 87.8, 89.2, 88.5, 88.6, 80.6, 92.4]
  ];
  const spread = [1.0, 2.7, 1.4, 0.7, 1.0, 1.3, 1.9];
  const mean = [75.36, 75.85, 76.82];
  const scores = [
    ['POPE F1', 87.9, 86.4, 88.6],
    ['MME-p', 1744.7, 1663.2, 1755.5],
    ['MME-r', 656.7, 722.5, 689.9],
    ['MMBench', 70.7, 87.0, 82.9],
    ['SEEDBench', 68.5, 78.3, 77.3],
    ['MMMU', 62.4, 62.3, 62.3],
    ['ScienceQA', 88.0, 92.5, 92.2],
    ['TextVQA', 82.3, 77.2, 81.3],
    ['OCRVQA', 63.2, 44.1, 62.8],
    ['OCRBench', 56.8, 65.9, 60.2],
    ['ChartQA', 82.7, 77.2, 78.1],
    ['DocVQA', 92.2, 91.6, 90.6],
    ['InfoVQA', 82.6, 84.1, 83.1],
    ['AI2D', 79.2, 82.2, 80.1],
    ['BLINK', 68.2, 60.3, 62.6],
    ['RealWorldQA', 70.3, 72.8, 73.3]
  ];
  const depth = [
    ['Without principles', gray, [84.6, 84.6, 83.3, 78.9]],
    ['With principles', blue, [87.7, 88.4, 88.8, 87.9]]
  ];

  function table(id, title, headers, rows, note) {
    const box = $('#' + id + ' .table-scroll');
    box.tabIndex = 0;
    box.setAttribute('role', 'region');
    box.setAttribute('aria-label', title);
    box.innerHTML = `<p>${note}</p><table aria-label="${title}">
      <thead><tr>${headers.map(label => `<th scope="col">${label}</th>`).join('')}</tr></thead>
      <tbody>${rows.map(([label, ...data]) => `<tr><th scope="row">${label}</th>${data.map(value =>
        `<td>${typeof value === 'number' ? value.toFixed(1) : value}</td>`).join('')}</tr>`).join('')}</tbody>
    </table>`;
  }

  table('objects', 'Table 2. Object hallucination scores',
    ['Method', 'POPE<br>precision', 'Recall<br>present', 'Recall<br>absent', 'POPE<br>accuracy',
      'POPE<br>F1', 'HallusionBench', 'AMBER-d'],
    objects.map(([name, ...values]) => [name, ...values.map((v, i) => name === 'GAP'
      ? `${v.toFixed(1)}<sub>±${spread[i].toFixed(1)}</sub>` : v)]),
    'GAP scores show the mean ± one standard deviation across three runs. On POPE, object presence is the positive class.');

  table('general', 'Table 3. Benchmark scores and difference between GAP and Instruct',
    ['Benchmark', ...methods, 'Δ vs. Instruct'],
    [['Mean excl. MME', ...mean], ...scores].map(([name, a, b, c], i) => {
      const format = n => n.toFixed(i ? 1 : 2);
      return [name, format(a), format(b), format(c), (c > a ? '+' : '−') + format(Math.abs(c - a))];
    }), 'The POPE F1 scores for Instruct and GAP average three seeds. Thinking uses a separate single run.');

  table('ablation', 'Table 4b. Module ablation',
    ['Configuration', 'Generations', 'Routes', 'Decision', 'Average'],
    [['Instruct', '0', '1', '–', 75.4],
      ['No evolution', '0', '2', 'Elite', 73.4],
      ['Single route', '2', '1', 'Elite', 73.0],
      ['Full GAP', '2', '2', 'Elite', 76.8],
      ['With aggregator', '2', '2', 'Aggregate', 74.8]],
    'Table 4b. Elite selection returns the top principle’s answer. Aggregation uses an extra model call to combine representative answers.');

  const charts = {
    'object-chart': {
      title: 'Score (%)', labels: ['POPE F1', 'HallusionBench', 'AMBER-d'],
      series: [['Instruct', gray, objects[0].slice(5)], ['GAP', blue, objects[5].slice(5)]]
    },
    'average-chart': {
      title: 'Mean score · 14 benchmarks', labels: methods,
      series: methods.map((name, i) => [name, [gray, orange, blue][i], [mean[i]]])
    },
    'depth-chart': {
      title: 'POPE recall for present objects (%)',
      labels: ['512', '1,024', '2,048', '4,096'], series: depth
    }
  };

  function draw(figure) {
    const width = figure.clientWidth;
    if (!width || figure.dataset.width === String(width)) return;
    figure.dataset.width = width;
    const {title, labels, series} = charts[figure.id];
    const line = figure.id === 'depth-chart';
    const average = figure.id === 'average-chart';
    const w = Math.max(300, Math.min(width, 800));
    const small = w < 510;
    const h = Math.max(260, Math.round(w / 2));
    const font = small ? 12 : 14;
    const left = small ? 32 : 42, right = w - (small ? 6 : 14);
    const top = line && w < 620 ? 74 : 51;
    const bottom = h - (line ? 54 : 36);
    const ticks = line ? [76, 80, 84, 88, 92] : [0, 20, 40, 60, 80, 100];
    const y = val => bottom - (val - ticks[0]) / (ticks.at(-1) - ticks[0]) * (bottom - top);
    const step = (right - left) / labels.length;
    const x = i => left + step * (i + 0.5);
    const parts = [];
    const text = (x, y, value, anchor = 'middle', color = muted, weight = 500, size = font) =>
      parts.push(`<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}" font-size="${size}" font-weight="${weight}">${value}</text>`);
    const swatch = (cx, cy, color) =>
      parts.push(`<rect x="${cx}" y="${cy - 10}" width="10" height="10" rx="2" fill="${color}"/>`);

    text(2, 19, title, 'start', ink, 600);
    // The mean chart labels each bar directly with its color key.
    if (!average) {
      const row = top === 74 ? 46 : 19;
      const start = row === 46 ? 2 : w - (line ? 325 : 157);
      const spacing = line ? (small ? 153 : 175) : 91;
      series.forEach(([name, color], i) => {
        const lx = start + spacing * i;
        swatch(lx, row, color);
        text(lx + 16, row, name, 'start', ink);
      });
    }
    ticks.forEach(tick => {
      parts.push(`<path d="M${left} ${y(tick)}H${right}" stroke="${tick === ticks[0] ? '#b7c3d4' : '#dce3ef'}"/>`);
      text(left - 8, y(tick) + 4, tick, 'end', muted, 400, font - 1);
    });
    labels.forEach((label, i) => {
      if (average) swatch(x(i) - (i === 2 ? 22 : 32), bottom + 23, series[i][1]);
      text(x(i) + (average ? 8 : 0), bottom + 23, label, 'middle', ink, 500, small ? 11.5 : font);
    });
    if (line) {
      text((left + right) / 2, h - 5, 'Token cap');
      series.forEach(([, color, values], i) => {
        const points = values.map((v, j) => `${x(j)},${y(v)}`).join(' ');
        parts.push(`<polyline points="${points}" stroke="${color}" stroke-width="2.7" stroke-linejoin="round"
          stroke-dasharray="${i ? 'none' : '6 4'}" fill="none"/>`);
        values.forEach((v, j) => {
          parts.push(`<circle cx="${x(j)}" cy="${y(v)}" r="4" fill="white" stroke="${color}" stroke-width="2.5"/>`);
          text(x(j), y(v) + (i ? -11 : 20), v.toFixed(1), 'middle', i ? blue : ink, 600);
        });
      });
    } else {
      const bw = average ? Math.min(104, step * 0.54) : Math.min(60, step * 0.32);
      const dx = Math.max(bw + 5, small ? 34 : 42) / 2;
      series.forEach(([, color, values], i) => values.forEach((v, j) => {
        const cx = average ? x(i) : x(j) + (i ? dx : -dx);
        parts.push(`<rect x="${cx - bw / 2}" y="${y(v)}" width="${bw}" height="${bottom - y(v)}" rx="2" fill="${color}"/>`);
        text(cx, y(v) - 8, v.toFixed(average ? 2 : 1), 'middle', color === blue ? blue : ink, 650);
      }));
    }
    const description = series.map(([name, , values]) => average ? `${name} ${values[0]}` :
      name + ' ' + values.map((v, j) => `${labels[j]} ${v.toFixed(1)}`).join(', ')).join('. ');
    figure.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${title}. ${description}"
      style="display:block;width:100%;height:auto;font-family:Arial,sans-serif;font-variant-numeric:tabular-nums">${parts.join('')}</svg>`;
  }

  const tabs = $('.tabs');
  const buttons = Array.from(tabs.querySelectorAll('button'));
  function choose(active) {
    for (const button of buttons) {
      button.setAttribute('aria-pressed', String(button === active));
      document.getElementById(button.getAttribute('aria-controls')).hidden = button !== active;
    }
    draw($('.result:not([hidden]) .chart'));
  }
  buttons.forEach((button, index) => {
    button.addEventListener('click', () => choose(button));
    button.addEventListener('keydown', event => {
      const next = {ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: buttons.length - 1}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      const target = buttons[(next + buttons.length) % buttons.length];
      target.focus();
      choose(target);
    });
  });
  tabs.hidden = false;
  choose(buttons[0]);
  if ('ResizeObserver' in window) {
    const observer = new ResizeObserver(entries => entries.forEach(entry => draw(entry.target)));
    document.querySelectorAll('.chart').forEach(figure => observer.observe(figure));
  } else {
    window.addEventListener('resize', () => draw($('.result:not([hidden]) .chart')));
  }

  const copy = $('#copy-bib');
  const message = copy.querySelector('span');
  let reset;
  copy.hidden = false;
  copy.addEventListener('click', async () => {
    const bib = $('#bibtex');
    let copied = false;
    try {
      await navigator.clipboard.writeText(bib.textContent.trim());
      copied = true;
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(bib);
      try { copied = document.execCommand('copy'); } catch { /* Keep selected for manual copy. */ }
      if (copied) selection.removeAllRanges();
    }
    message.textContent = copied ? 'Copied' : 'Text selected';
    clearTimeout(reset);
    reset = setTimeout(() => { message.textContent = 'Copy BibTeX'; }, 2200);
  });
})();
