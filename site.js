const player = document.getElementById('player');
const playlist = document.querySelector('.playlist');
const captions = {
  clean: document.getElementById('demo-caption').textContent,
  partial: 'Foliage obstructs part of the depth camera. The robot clears a 0.90 m gap using the remaining terrain cues. It succeeded in 17 of 20 trials at this width.',
  platform: 'With the camera fully covered, the Go2-W climbs a 0.80 m platform. It succeeded in 19 of 20 trials at this height.',
  stairs: 'All 25 patches turn red when the camera is covered. The robot uses joint and body feedback to climb the stairs.',
  outdoor: 'The Go2-W covered approximately 500 m in 12 minutes. The same policy handled tall grass, wet soil, stairs and a 0.65 m rock without retraining or manual controller switching. An operator provided speed and steering commands.'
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
document.querySelector('.actions .primary').addEventListener('click', () => playTrial('clean'));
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
