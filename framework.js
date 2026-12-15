// Rectangles use the original diagram's half-resolution coordinates (1750 × 718).
// Smaller components follow their parent regions so they receive pointer events first.
const diagramGroups = [
  {
    phase: 'Training',
    modules: [
      [[15, 15, 288, 180], 'Depth and synthetic masks', 'Training randomly masks none, some or all patches at the fusion input. This simulates VTE rejection without exposing the policy to test-time depth corruptions.'],
      [[16, 195, 286, 114], 'Depth autoencoder', 'A CNN autoencoder learns to reconstruct depth frames from rollouts. Its encoder supplies the patch features, and its reconstruction provides a check on the entire frame.'],
      [[17, 309, 285, 165], 'Terrain height scan', 'The simulator provides the teacher with a local height scan. The student learns to infer upcoming terrain from depth and proprioception.'],
      [[323, 15, 431, 206], 'Student observations', 'The student runs in every simulation environment. Its history encoder estimates the adaptation context, while TCF combines masked depth with proprioceptive history to estimate terrain.'],
      [[536, 19, 211, 101], 'Trust-conditioned fusion', 'The query encodes motion and visual trust. Attention uses the accepted visual patches and proprioceptive features. A GRU carries information across frames.'],
      [[536, 121, 211, 98], 'History encoder', 'The history encoder uses recent proprioceptive observations to infer the adaptation context that the teacher learns from privileged simulation information.'],
      [[781, 29, 89, 186], 'Student features', 'The student produces a terrain representation and an adaptation context. The shared actor uses these features together with the current proprioceptive state.'],
      [[325, 261, 430, 213], 'Teacher network', 'The training-only teacher uses a terrain height scan and privileged environment factors. Its terrain and context features provide targets for the student.'],
      [[337, 270, 405, 92], 'Privileged encoder', 'The teacher encodes mass, friction, motor strength and contact information into the adaptation context.'],
      [[528, 365, 216, 104], 'Scan encoder', 'The teacher encodes a privileged local height scan into a representation of the upcoming terrain. The scan encoder is frozen after the actor switches to student features.'],
      [[779, 273, 92, 195], 'Teacher features', 'Teacher features guide the actor early in training and provide distillation targets for the student.'],
      [[761, 216, 111, 56], 'Feature distillation', 'The student minimizes squared errors in the terrain and context representations. Gradients from these losses stop at the teacher targets.'],
      [[872, 122, 109, 257], 'Teacher–student switch', 'The actor starts with teacher features. During training, the fraction of environments using student features gradually rises to one.'],
      [[981, 164, 216, 126], 'Shared actor', 'The shared actor takes the proprioceptive state, terrain representation and adaptation context as input. It outputs 16 targets for the legs and wheels.'],
      [[981, 291, 216, 135], 'Critic and PPO', 'The critic uses privileged simulation information during training. PPO updates the actor and critic using rollouts from the scheduled teacher or student interface.'],
      [[1202, 14, 254, 462], 'Simulated obstacle courses', 'Each course contains ten obstacles of increasing difficulty. Gaps reach 0.90 m in width, steps reach 0.80 m in height and staircase risers reach 0.20 m.'],
      [[1480, 12, 262, 463], 'Reading the diagram', 'Solid and dashed arrows identify student and teacher paths. Flames mark trainable modules, snowflakes mark frozen modules and yellow slashes stop gradients.']
    ]
  },
  {
    phase: 'On the robot',
    modules: [
      [[8, 502, 473, 208], 'Visual Trust Estimator', 'The Visual Trust Estimator (VTE) runs at 10 Hz. It checks individual depth patches and the whole frame before fusion.'],
      [[177, 543, 146, 71], 'Patch memory bank', 'Each patch is compared with clean features from the same position. Its nearest-neighbor distance must be at or below a threshold calibrated on clean rollouts.'],
      [[178, 615, 145, 91], 'Whole-frame check', 'The autoencoder checks reconstruction MSE and gradient MSE. Each threshold is the mean of that error on real frames with the camera fully covered. Exceeding either threshold masks the entire frame.'],
      [[338, 542, 137, 154], 'Trust mask', 'Each patch is either accepted or rejected. TCF receives the masked depth frame and the binary trust mask. Proprioceptive features remain unmasked.'],
      [[506, 501, 330, 208], 'Onboard student', 'The student uses masked depth and proprioceptive history. The privileged teacher is used only during training.'],
      [[649, 507, 174, 95], 'Fusion on the robot', 'Attention combines trusted visual features with proprioceptive features. When no patch is trusted, it attends only to proprioception. A GRU maintains recurrent state.'],
      [[649, 603, 174, 99], 'Motion history', 'A history of proprioceptive observations provides the adaptation context for the shared actor.'],
      [[851, 503, 94, 198], 'Onboard features', 'Depth acquisition, visual trust estimation and trust-conditioned fusion run at 10 Hz. The actor runs at 50 Hz.'],
      [[954, 556, 181, 105], 'Robot controller', 'The same actor produces leg and wheel targets under clean, locally degraded and globally degraded conditions. It runs at 50 Hz on the Go2-W.'],
      [[1139, 496, 205, 212], 'Clear view', 'Reliable depth helps the robot anticipate terrain before contact. The outdoor route included an irregularly shaped 0.65 m rock.'],
      [[1345, 496, 201, 212], 'Partial occlusion', 'Foliage blocks part of the depth camera view. TrustLoco achieved 85% success on the 0.90 m gap under local degradation (Figure 4).'],
      [[1547, 496, 199, 212], 'Full occlusion', 'With the camera covered, the Go2-W climbed a 0.80 m platform with 95% success across 20 trials. Figure 4 gives no gap success rate under global degradation.']
    ]
  }
];

const figure = document.querySelector('#framework');
const shell = figure.querySelector('.diagram-shell');
const diagram = shell.querySelector('.diagram');
const map = shell.querySelector('.diagram-map');
const spotlight = shell.querySelector('.spotlight');
const details = shell.querySelector('.component-info');
const closeDetails = details.querySelector('.dismiss');
const picker = shell.querySelector('select');
const compact = window.matchMedia('(max-width: 820px), (hover: none)');
const components = [];
let active = null;
let pinned = false;
let leaveTimer;

for (const group of diagramGroups) {
  const options = document.createElement('optgroup');
  options.label = group.phase;
  picker.append(options);
  for (const [[x, y, w, h], title, description] of group.modules) {
    const index = components.length;
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-label', group.phase + ' · ' + title);
    button.setAttribute('aria-pressed', 'false');
    button.setAttribute('aria-controls', 'component-description');
    button.tabIndex = index === 0 ? 0 : -1;
    const bounds = {
      left: x / 1750 * 100 + '%', top: y / 718 * 100 + '%',
      width: w / 1750 * 100 + '%', height: h / 718 * 100 + '%'
    };
    Object.assign(button.style, bounds);
    components.push({ phase: group.phase, title, description, bounds, button });
    options.append(new Option(title, index));
    map.append(button);
    button.addEventListener('pointerenter', event => {
      clearTimeout(leaveTimer);
      if (!pinned && event.pointerType !== 'touch') show(index, false);
    });
    button.addEventListener('focus', () => {
      if (button.matches(':focus-visible') && !pinned) show(index, false);
    });
    button.addEventListener('click', () => {
      if (pinned && index === active) clearSelection();
      else show(index, true);
    });
  }
}
shell.querySelector('.diagram-controls').hidden = false;

function positionDetails() {
  if (active === null || compact.matches) return;
  const target = components[active].button.getBoundingClientRect();
  const outer = shell.getBoundingClientRect();
  const topLimit = document.querySelector('.site-head').getBoundingClientRect().bottom + 10;
  const rightSide = target.left + target.width / 2 < outer.left + outer.width / 2;
  const left = rightSide ? target.right + 14 : target.left - details.offsetWidth - 14;
  const top = target.top + (target.height - details.offsetHeight) / 2;
  const visibleBottom = Math.min(outer.bottom, window.innerHeight) - 10;
  const y = Math.max(topLimit, Math.min(top, visibleBottom - details.offsetHeight));
  const maxOffset = outer.height - details.offsetHeight - 8;
  details.style.left = Math.max(6, Math.min(left - outer.left, outer.width - details.offsetWidth - 8)) + 'px';
  details.style.top = Math.max(5, Math.min(y - outer.top, maxOffset)) + 'px';
}

function show(index, pin) {
  clearTimeout(leaveTimer);
  const item = components[index];
  if (active !== index) {
    details.querySelector('.component-stage').textContent = item.phase;
    details.querySelector('h3').textContent = item.title;
    details.querySelector('.component-copy').textContent = item.description;
  }
  active = index;
  pinned = pin;
  for (const {button} of components) {
    button.tabIndex = button === item.button ? 0 : -1;
    button.setAttribute('aria-pressed', String(pin && button === item.button));
  }
  picker.value = String(index);
  Object.assign(spotlight.style, item.bounds);
  spotlight.hidden = details.hidden = false;
  closeDetails.hidden = !pin;
  details.classList.toggle('pinned', pin);
  positionDetails();
}

function clearSelection() {
  clearTimeout(leaveTimer);
  if (active !== null) components[active].button.setAttribute('aria-pressed', 'false');
  active = null;
  pinned = false;
  picker.value = '';
  spotlight.hidden = details.hidden = true;
}

function step(direction, focus = false) {
  const start = active ?? (direction > 0 ? -1 : 0);
  const index = (start + direction + components.length) % components.length;
  show(index, true);
  if (focus) components[index].button.focus({preventScroll:true});
}

function scheduleClose() {
  clearTimeout(leaveTimer);
  if (!pinned) leaveTimer = setTimeout(clearSelection, 110);
}
map.addEventListener('pointerleave', scheduleClose);
map.addEventListener('pointerover', event => {
  if (event.target === map) scheduleClose();
});
map.addEventListener('keydown', event => {
  if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) {
    event.preventDefault();
    step(['ArrowLeft', 'ArrowUp'].includes(event.key) ? -1 : 1, true);
  }
});
picker.addEventListener('change', () => {
  if (picker.value === '') clearSelection();
  else show(Number(picker.value), true);
});
for (const button of shell.querySelectorAll('[data-step]')) {
  button.addEventListener('click', () => step(Number(button.dataset.step)));
}
closeDetails.addEventListener('click', () => {
  clearSelection();
  picker.focus({preventScroll:true});
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && active !== null) clearSelection();
});
document.addEventListener('pointerdown', event => {
  if (!shell.contains(event.target) || event.target === map) clearSelection();
});
shell.addEventListener('focusout', event => {
  if (!pinned && !shell.contains(event.relatedTarget)) clearSelection();
});
window.addEventListener('resize', positionDetails);
window.addEventListener('scroll', positionDetails, {passive:true});
