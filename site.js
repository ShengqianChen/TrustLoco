const player = document.getElementById('player');
const overview = document.getElementById('overview-player');
const startFilm = document.querySelector('.start-film');
const chapters = [...document.querySelectorAll('.chapters a')];
const starts = chapters.map(link => Number(link.hash.slice(3)));

function playOverview() {
  overview.controls = true;
  if (document.activeElement === startFilm) overview.focus({ preventScroll: true });
  startFilm.hidden = true;
  overview.play().catch(() => {
    // Keep native playback controls available if the browser blocks play().
  });
}

overview.controls = false;
startFilm.hidden = false;
startFilm.addEventListener('click', playOverview);
document.getElementById('watch-video').addEventListener('click', playOverview);
chapters.forEach((link, index) => {
  link.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    overview.currentTime = starts[index];
    playOverview();
    overview.scrollIntoView({ block: 'nearest' });
  });
});
overview.addEventListener('timeupdate', () => {
  const time = overview.currentTime;
  chapters.forEach((link, i) => {
    if (time >= starts[i] && time < (starts[i + 1] ?? Infinity)) {
      link.setAttribute('aria-current', 'time');
    } else {
      link.removeAttribute('aria-current');
    }
  });
});
overview.addEventListener('play', () => player.pause());
player.addEventListener('play', () => overview.pause());

const playlist = document.querySelector('.playlist');
const captions = {
  clean: document.getElementById('demo-caption').textContent,
  partial: 'Foliage obstructs part of the camera view. At 0.90 m, TrustLoco achieved 85% gap success under local degradation across 20 trials (Figure 4).',
  platform: 'A box fully encloses the depth camera. At 0.80 m, TrustLoco achieved 95% platform success under global degradation across 20 trials (Figure 4).',
  stairs: 'With the camera covered, VTE rejects all depth patches. TCF then attends only to proprioceptive features as the Go2-W climbs the stairs (Figure 5).',
  outdoor: 'The Go2-W covered approximately 500 m in 12 minutes without retraining or manual controller switching. The route included tall grass, wet soil, rubberized pavement, stairs and a 0.65 m rock under changing light (Figure 6).'
};

function playTrial(key) {
  const selected = playlist.querySelector('[data-video="' + key + '"]');
  for (const item of playlist.children) {
    item.setAttribute('aria-pressed', String(item === selected));
  }
  if (playlist.scrollWidth > playlist.clientWidth) {
    playlist.scrollLeft = selected.offsetLeft - playlist.offsetLeft - 6;
  }
  const url = 'media/' + key + '.mp4';
  if (player.getAttribute('src') !== url) {
    player.poster = 'media/' + key + '.jpg';
    player.src = url;
    player.setAttribute('aria-label', selected.querySelector('strong').textContent + ', ' + selected.querySelector('small').textContent);
    document.getElementById('demo-caption').textContent = captions[key];
  } else {
    player.currentTime = 0;
  }
  player.play().catch(() => {
    // Native controls remain available when a browser requires a second tap.
    if (player.error) document.getElementById('demo-caption').textContent = 'Video unavailable. Select another trial or try again.';
  });
}

playlist.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (button) playTrial(button.dataset.video);
});
document.getElementById('field-link').addEventListener('click', () => playTrial('outdoor'));
const visibility = new IntersectionObserver(entries => {
  if (!entries[0].isIntersecting && !player.paused && player.currentTime > 1) player.pause();
});
visibility.observe(player);

// Use the paper's table cells as the common source for both views.
const settings = document.querySelector('.settings');
const rows = document.querySelectorAll('.corruptions tbody tr');
const bars = document.querySelectorAll('.graph dd');

function selected(key) {
  return settings.querySelector('[data-' + key + '][aria-pressed="true"]').dataset[key];
}

function showResults() {
  const noise = selected('noise');
  const level = Number(selected('level')) + 1;
  const metric = selected('metric');
  const title = metric === 'success' ? 'Success rate' : 'MXD';
  document.getElementById('graph-metric').textContent = title;
  document.getElementById('condition').textContent = noise + ' · L' + level;
  document.getElementById('matrix-heading').textContent = title + ' across all conditions (%)';

  for (const row of rows) {
    const active = row.dataset.condition === noise + '-' + level;
    row.classList.toggle('selected', active);
    const cells = Array.from(row.querySelectorAll('td'));
    const best = Math.max(...cells.map(cell => Number(cell.dataset[metric])));
    cells.forEach((cell, i) => {
      const value = cell.dataset[metric];
      cell.textContent = value;
      cell.classList.toggle('best', Number(value) === best);
      if (active) {
        bars[i].querySelector('span').style.setProperty('--value', value + '%');
        bars[i].querySelector('strong').textContent = value + '%';
      }
    });
  }
}

function onSelection(container, update) {
  container.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    for (const sibling of button.parentElement.querySelectorAll('button')) {
      sibling.setAttribute('aria-pressed', String(sibling === button));
    }
    update(button);
  });
}

function showObstacle(button) {
  const platform = button.dataset.trial === 'platform';
  document.getElementById('platform-results').hidden = !platform;
  document.getElementById('gap-results').hidden = platform;
}

onSelection(settings, showResults);
showResults();
onSelection(document.querySelector('.trial-choice'), showObstacle);
showObstacle(document.querySelector('.trial-choice [aria-pressed="true"]'));

const copy = document.getElementById('copy');
let resetCopy;
copy.addEventListener('click', async () => {
  const bib = document.getElementById('bib');
  const status = document.getElementById('copy-status');
  try {
    await navigator.clipboard.writeText(bib.textContent);
    copy.textContent = 'Copied!';
    status.textContent = '';
    clearTimeout(resetCopy);
    resetCopy = setTimeout(() => { copy.textContent = 'Copy BibTeX'; }, 2200);
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(bib);
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = 'Citation selected. Use your device’s Copy command or download the .bib file.';
  }
});
