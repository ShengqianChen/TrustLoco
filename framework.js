// Rectangles use the original diagram's half-resolution coordinates (1750 × 718).
// Smaller components follow their parent regions so they receive pointer events first.
const diagramGroups = [
  {
    phase: 'Training',
    modules: [
      [[15, 15, 288, 180], 'Depth and synthetic masks', 'The simulator supplies a depth image. During training, the student sees all, some or none of its patches so it can practice moving with different amounts of visual information.'],
      [[16, 195, 286, 114], 'Depth autoencoder', 'A separate optimizer trains the autoencoder to reconstruct clean depth frames. Its encoder later supplies patch features, and reconstruction errors help detect camera failure.'],
      [[17, 309, 285, 165], 'Terrain height scan', 'The teacher can read a local height map directly from the simulator. The student learns to estimate the same terrain features from sensors available on the robot.'],
      [[323, 15, 431, 206], 'Student observations', 'The student runs in every simulated environment. Its two encoders use the masked camera image and recent body motion to estimate terrain and dynamics.'],
      [[536, 19, 211, 101], 'Trust-conditioned fusion', 'The fusion encoder combines accepted visual patches with five frames of joint and body motion. The mask blocks unreliable visual inputs from attention.'],
      [[536, 121, 211, 98], 'History encoder', 'The student uses ten recent observations to estimate how the robot and the ground interact. It learns a 20-dimensional context vector from the teacher.'],
      [[781, 29, 89, 186], 'Student features', 'The student supplies a 32-dimensional terrain representation and a 20-dimensional dynamics representation. The actor can use them in the same way as the teacher’s features.'],
      [[325, 261, 430, 213], 'Teacher network', 'During training the teacher has access to terrain geometry and physical properties that the robot cannot measure directly. Its representations serve as targets for the student.'],
      [[337, 270, 405, 92], 'Privileged encoder', 'Mass, friction, motor strength and contact information help the teacher describe the dynamics of each simulated environment. The student must infer this context from motion.'],
      [[528, 365, 216, 104], 'Scan encoder', 'The teacher compresses 176 terrain heights into a 32-dimensional representation of upcoming geometry. This guides the student as it learns to anticipate obstacles.'],
      [[779, 273, 92, 195], 'Teacher features', 'The teacher supplies terrain and dynamics features to the actor early in training. These same features provide training targets for the student.'],
      [[761, 216, 111, 56], 'Feature distillation', 'The student minimizes the squared error between its features and the teacher’s terrain and dynamics features. The teacher targets stay fixed during this update.'],
      [[872, 122, 109, 257], 'Teacher–student switch', 'The actor starts with teacher features. The fraction of environments using student features gradually rises from zero to 100%. This switch operates during training.'],
      [[981, 164, 216, 126], 'Shared actor', 'One actor combines the selected features with the robot state and predicted velocity. It produces commands for all 12 leg joints and four wheels.'],
      [[981, 291, 216, 135], 'Critic and PPO', 'The critic uses privileged simulation state to estimate expected return. Proximal policy optimization uses that estimate to update the actor during training.'],
      [[1202, 14, 254, 462], 'Simulated obstacle courses', 'The robot trains on progressively harder terrain. Evaluation courses include staircases, gaps up to 0.90 m wide and steps up to 0.80 m high.'],
      [[1480, 12, 262, 463], 'Reading the diagram', 'Solid arrows trace the student path and dashed arrows trace the teacher path. Flames mark trainable modules, snowflakes mark frozen modules and yellow slashes stop gradients.']
    ]
  },
  {
    phase: 'On the robot',
    modules: [
      [[8, 502, 473, 208], 'Visual Trust Estimator', 'At 10 Hz, the estimator checks each 55 × 85 depth frame. It can reject individual patches or mask the entire image if the camera becomes unreliable.'],
      [[177, 543, 146, 71], 'Patch memory bank', 'Each patch has a bank of clean examples from its own grid position. The estimator rejects a patch when its nearest clean example is too far away in feature space.'],
      [[178, 615, 145, 91], 'Whole-frame check', 'The autoencoder checks depth reconstruction and edge errors. If either exceeds its threshold, or if over 20 of the 25 patches fail, the estimator masks the whole frame.'],
      [[338, 542, 137, 154], 'Trust mask', 'One binary decision per patch forms a 5 × 5 mask. The fusion module receives both the filtered depth image and the mask, so it knows exactly which regions to ignore.'],
      [[506, 501, 330, 208], 'Onboard student', 'Only onboard sensors supply the student at deployment. The robot keeps the same trained weights as lighting and visibility change.'],
      [[649, 507, 174, 95], 'Fusion on the robot', 'Attention combines up to 25 visual tokens with eight body-motion tokens. When all depth patches fail, attention uses only the motion tokens. A recurrent state carries information across frames.'],
      [[649, 603, 174, 99], 'Motion history', 'The history encoder tracks recent body and joint motion. It estimates the dynamics context the actor needs to adapt to contact without a privileged simulator state.'],
      [[851, 503, 94, 198], 'Onboard features', 'The robot updates the terrain representation at 10 Hz. Between perception updates the controller reuses the most recent complete estimate.'],
      [[954, 556, 181, 105], 'Robot controller', 'The actor runs at 50 Hz and produces 16 commands for leg positions and wheel speeds. The robot uses the same actor under clear, partially blocked and fully blocked views.'],
      [[1139, 496, 205, 212], 'Clear view', 'With reliable depth, the robot can anticipate a change in height before its wheels touch the obstacle. Here it climbs a rock on the outdoor route.'],
      [[1345, 496, 201, 212], 'Partial occlusion', 'The robot can still see part of the landing area. With partial occlusion, it cleared a 0.90 m gap in 17 of 20 hardware trials.'],
      [[1547, 496, 199, 212], 'Full occlusion', 'With the camera covered, joint and body feedback guide the climb. The robot scaled the 0.80 m platform in 19 of 20 trials. Gap jumping still required visual preview.']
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
