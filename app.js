import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { prepare, apply, dispose } from './materials.js?v=4fa236a41ef1';

const loader = new GLTFLoader();
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const narrow = matchMedia('(max-width: 680px)');
const icon = name => `<svg aria-hidden="true"><use href="#${name}"/></svg>`;
const menu = document.querySelector('.menu');
function toggleMenu(open) {
  menu.setAttribute('aria-expanded', open);
  document.querySelector('#links').classList.toggle('open', open);
}
menu.onclick = () => toggleMenu(menu.getAttribute('aria-expanded') !== 'true');
document.addEventListener('click', e => { if (!menu.contains(e.target)) toggleMenu(false); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') toggleMenu(false); });

const dialog = document.querySelector('#image-dialog');
dialog.querySelector('button').onclick = () => dialog.close();
dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
function reference({url, label}, caption = label) {
  const button = document.createElement('button');
  const image = new Image();
  image.loading = 'lazy';
  image.alt = label;
  image.src = url;
  button.append(image, caption);
  button.setAttribute('aria-label', 'Expand ' + label);
  button.onclick = () => {
    const full = dialog.querySelector('img');
    full.src = url;
    full.alt = label;
    dialog.querySelector('p').textContent = label;
    dialog.showModal();
  };
  return button;
}

const cfg = await fetch('./content.json?v=2950ac73f34d').then(r => r.json());
const [mesh, patch, rgb, normal] = cfg.generation.references;
for (const selector of ['#inputs', '#method-inputs']) {
  document.querySelector(selector).append(reference(mesh), reference(patch));
}
document.querySelector('#method-refs').append(reference(rgb, 'Color'), reference(normal, 'Normals'));
document.querySelector('#fish-prompt').textContent = cfg.generation.prompt;
for (const model of cfg.patches.models) {
  const p = document.createElement('p');
  p.textContent = model.prompt;
  document.querySelector('.prompts').append(p);
}
const titles = {
  generation: ['Fish'],
  patches: ['Strawberry dimples', 'Dragon scales', 'Gold filigree'],
  editing: ['Original', 'Linen shade', 'Terrazzo base'],
  baseline_plate: ['NeuralCarving', 'TRELLIS.2', 'MaterialAnything']
};

// Each comparison keeps a single camera pose, even if one model loads later.
class Group {
  constructor(el) {
    this.el = el;
    this.id = el.dataset.section;
    this.data = cfg[this.id];
    this.gallery = this.id === "gallery";
    this.single = this.data.models.length === 1;
    this.selected = 0;
    this.angle = 0;
    this.time = 0;
    this.dirty = true;
    this.resetPose();
    el.innerHTML = `
      <div class="labels"></div>
      <div class="viewers"></div>
      <div class="toolbar">
        <label class="switch"><input type="checkbox" checked role="switch">Normal map</label>
        <button class="spin" aria-pressed="false"></button>
        <button class="light" aria-pressed="false" title="Rotate light">${icon('sun')} Light</button>
        <button class="magnify" aria-pressed="false" title="Magnify the surface">${icon('lens')} Lens</button>
        <button class="reset icon" aria-label="Reset view" title="Reset view">${icon('reset')}</button>
        <button class="expand icon" aria-label="Fullscreen" title="Fullscreen">${icon('expand')}</button>
      </div>
      <div class="settings">
        <select aria-label="Display mode">
          <option value="3">Full material</option>
          <option value="16">Neutral material</option>
          <option value="11">World normals</option>
          <option value="0">Geometry normals</option>
          <option value="4">Base color</option>
          <option value="12">Wireframe</option>
        </select>
        <label>Light angle <input type="range" min="-180" max="180" value="0"></label>
      </div>`;
    const find = s => el.querySelector(s);
    this.normal = find('.switch input');
    this.mode = find('select');
    this.range = find('input[type=range]');
    this.spin = find('.spin');
    this.light = find('.light');
    this.expand = find('.expand');
    this.setupLens();
    if (this.gallery) {
      this.setupGallery();
    } else {
      this.items = this.data.models.map((model, i) => this.pane(model, i));
      this.select(0);
    }
    this.motion(reducedMotion.matches ? null : 'spin');
    this.spin.onclick = () => this.motion(this.motionType === 'spin' ? null : 'spin');
    this.light.onclick = () => this.motion(this.motionType === 'light' ? null : 'light');
    this.range.oninput = () => {
      this.motion(null);
      this.angle = THREE.MathUtils.degToRad(+this.range.value);
      this.dirty = true;
    };
    this.mode.onchange = this.normal.onchange = () => this.updateMode();
    find('.reset').onclick = () => {
      this.motion(null);
      this.toggleLens(false);
      this.mode.value = '3';
      this.normal.checked = true;
      this.time = this.angle = this.range.value = 0;
      this.resetPose();
      this.sync();
      this.updateMode();
    };
    this.expand.onclick = async () => {
      if (document.fullscreenElement) return document.exitFullscreen();
      if (el.requestFullscreen) {
        try { await el.requestFullscreen(); return; } catch { /* use CSS on iOS */ }
      }
      el.classList.toggle('maximized');
      this.fullscreenLabel();
    };
    document.addEventListener('fullscreenchange', () => this.fullscreenLabel());
    document.addEventListener('keydown', e => {
      if (e.key !== "Escape") return;
      el.classList.remove("maximized");
      this.fullscreenLabel();
    });
    reducedMotion.addEventListener('change', () => { if (reducedMotion.matches) this.motion(null); });

    // Preload before scrolling into view, and reclaim GPU memory far off screen.
    new IntersectionObserver(([entry]) => {
      clearTimeout(this.cleanup);
      this.nearby = entry.isIntersecting;
      if (this.nearby) this.load();
      else this.cleanup = setTimeout(() => this.release(), 15000);
    }, {rootMargin: '480px 0px'}).observe(el);
    new IntersectionObserver(([entry]) => { this.visible = entry.isIntersecting; }).observe(el);
  }

  setupGallery() {
    const models = this.data.models;
    const wrap = i => (i + models.length) % models.length;
    const nav = document.createElement('div');
    nav.className = 'carousel-nav';
    nav.innerHTML = `
      <button class="previous" aria-label="Previous object">${icon('arrow')}</button>
      <div class="thumbs" aria-label="Select an object"></div>
      <button class="next" aria-label="Next object">${icon('arrow')}</button>`;
    this.el.prepend(nav);
    const strip = nav.querySelector('.thumbs');
    const buttons = models.map((model, i) => {
      const button = document.createElement('button');
      button.title = model.label;
      button.setAttribute('aria-label', model.label);
      const img = new Image();
      img.alt = '';
      img.src = model.poster;
      button.append(img);
      button.onclick = () => change(i);
      strip.append(button);
      return button;
    });
    const refs = document.createElement('button');
    refs.id = 'references';
    refs.textContent = 'References';
    refs.setAttribute('aria-pressed', false);
    refs.onclick = () => refs.setAttribute('aria-pressed', this.el.classList.toggle('show-refs'));
    this.el.querySelector('.settings').append(refs);
    const grid = this.el.querySelector('.viewers');
    grid.setAttribute('aria-live', 'polite');
    let current = narrow.matches ? 0 : 1;
    const centerThumbnail = behavior => {
      const chosen = buttons[current];
      strip.scrollTo({left:chosen.offsetLeft + (chosen.offsetWidth - strip.clientWidth) / 2, behavior});
    };
    new ResizeObserver(() => centerThumbnail('instant')).observe(strip);
    this.items = [];
    const change = (index, direction = 0) => {
      current = wrap(index);
      const indices = narrow.matches ? [current] : [wrap(current - 1), current, wrap(current + 1)];
      const previous = this.items;
      const next = indices.map(i => previous.find(p => p.model === models[i]) || this.pane(models[i], i));
      for (const old of previous) {
        if (next.includes(old)) continue;
        this.release([old]);
        old.pane.remove();
      }
      this.items = next;
      this.selected = indices.indexOf(current);
      next.forEach((item, j) => {
        grid.append(item.pane);
        item.pane.classList.toggle('selected', j === this.selected);
        if (direction && !reducedMotion.matches) {
          item.pane.animate([{transform:'translateX(' + direction * 36 + 'px)',opacity:.55},
            {transform:'translateX(0)',opacity:1}], {duration:240,easing:'ease-out'});
        }
      });
      buttons.forEach((b, i) => {
        b.setAttribute('aria-pressed', current === i);
        b.classList.toggle('in-view', indices.includes(i));
      });
      centerThumbnail(reducedMotion.matches ? 'instant' : 'smooth');
      if (this.magnifying) {
        this.pinned = false;
        this.placeLens(next[this.selected], .5, .5);
      }
      this.dirty = true;
      if (this.nearby) this.load();
    };
    nav.querySelector('.previous').onclick = () => change(current - 1, -1);
    nav.querySelector('.next').onclick = () => change(current + 1, 1);
    nav.onkeydown = e => {
      if (!['ArrowLeft','ArrowRight'].includes(e.key)) return;
      e.preventDefault();
      const step = e.key === 'ArrowRight' ? 1 : -1;
      change(current + step, step);
      buttons[current].focus({preventScroll:true});
    };
    narrow.addEventListener('change', () => change(current));
    change(current);
  }

  setupLens() {
    const button = this.el.querySelector('.magnify');
    this.lensButton = button;
    this.el.addEventListener('keydown', e => {
      if (e.key === 'Escape' && this.magnifying) this.toggleLens(false);
    });
    this.lens = document.createElement('div');
    this.lens.className = 'focus-lens';
    this.lens.innerHTML = '<canvas aria-hidden="true"></canvas><span>3×</span>';
    this.lensCamera = new THREE.PerspectiveCamera();
    this.lensContext = this.lens.querySelector('canvas').getContext('2d');
    this.lensHelp = document.createElement('p');
    this.lensHelp.className = 'lens-help';
    this.lensHelp.hidden = true;
    this.lensHelp.textContent = matchMedia('(pointer:coarse)').matches
      ? 'Tap to move the lens. Drag to rotate.'
      : 'Move to inspect. Click to pin or release. Drag to rotate.';
    this.el.append(this.lensHelp);
    button.onclick = () => this.toggleLens(!this.magnifying);
  }

  toggleLens(enabled) {
    this.magnifying = enabled;
    this.lensButton.setAttribute('aria-pressed', enabled);
    this.lensHelp.hidden = !enabled;
    this.pinned = false;
    if (enabled) {
      this.motion(null);
      this.placeLens(this.items[this.selected], .5, .5);
    } else {
      this.focusPane = null;
      this.lens.remove();
    }
  }

  placeLens(p, x, y) {
    this.focusPane = p;
    this.lensPoint = [THREE.MathUtils.clamp(x,0,1), THREE.MathUtils.clamp(y,0,1)];
    if (this.lens.parentElement !== p.vp) p.vp.append(this.lens);
    this.lens.hidden = !p.camera;
    this.lens.classList.toggle('pinned', this.pinned);
    this.dirty = true;
  }

  bindLens(canvas, p) {
    const locate = e => {
      const r = canvas.getBoundingClientRect();
      this.placeLens(p, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
    };
    let down;
    canvas.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
    canvas.addEventListener('pointermove', e => {
      if (this.magnifying && !this.pinned && !e.buttons && e.pointerType !== 'touch') locate(e);
    });
    canvas.addEventListener('pointerup', e => {
      if (!this.magnifying || !down || Math.hypot(e.clientX-down[0],e.clientY-down[1])>5) return;
      this.pinned = e.pointerType === 'touch' || !this.pinned || p !== this.focusPane;
      locate(e);
    });
  }

  lensKey(e, p) {
    if (!this.magnifying) return false;
    if (e.key === 'Escape') { this.toggleLens(false); return true; }
    if (!e.shiftKey || !e.key.startsWith('Arrow')) return false;
    e.preventDefault();
    const [x,y] = this.lensPoint;
    const dx = Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft');
    const dy = Number(e.key === 'ArrowDown') - Number(e.key === 'ArrowUp');
    this.placeLens(p, x + dx * .035, y + dy * .035);
    return true;
  }

  // Render an off-axis close-up at full pixel density before drawing the base view.
  // This keeps the material, viewpoint and lighting identical in both passes.
  drawLens({renderer, camera, scene, vp}) {
    const w = vp.clientWidth, h = vp.clientHeight;
    if (!w || !h) return;
    const d = Math.min(192, Math.round(Math.min(w,h)*.53));
    const x = this.lensPoint[0]*w, y = this.lensPoint[1]*h;
    const focus = this.lensCamera.copy(camera);
    focus.setViewOffset(w,h,x-d/6,y-d/6,d/3,d/3);
    renderer.setViewport(0,0,d,d);
    renderer.render(scene,focus);
    renderer.setViewport(0,0,w,h);
    const ctx = this.lensContext;
    const size = Math.floor(d * renderer.getPixelRatio());
    if (ctx.canvas.width !== size || ctx.canvas.height !== size) {
      ctx.canvas.width = ctx.canvas.height = size;
    }
    ctx.clearRect(0,0,size,size);
    const base = renderer.domElement;
    ctx.drawImage(base,0,base.height-size,size,size,0,0,size,size);
    this.lens.hidden = false;
    Object.assign(this.lens.style,{left:x+'px',top:y+'px',width:d+'px',height:d+'px'});
  }

  fullscreenLabel() {
    const open = this.el.matches(':fullscreen, .maximized');
    this.expand.title = open ? 'Exit fullscreen' : 'Fullscreen';
    this.expand.setAttribute('aria-label', this.expand.title);
  }

  pane(model, i) {
    const title = this.gallery ? model.label : titles[this.id][i];
    const label = document.createElement('button');
    label.textContent = title;
    label.onclick = () => this.select(i);
    if (!this.gallery) this.el.querySelector('.labels').append(label);
    const pane = document.createElement('article');
    const vp = document.createElement('div');
    vp.className = 'viewport';
    vp.tabIndex = 0;
    vp.setAttribute('role', 'group');
    vp.setAttribute('aria-label', title + ' in 3D. Drag or use arrow keys to rotate, + and − to zoom.');
    const poster = new Image();
    poster.src = model.poster;
    poster.loading = this.single ? 'eager' : 'lazy';
    poster.alt = title;
    const status = document.createElement('div');
    status.setAttribute('role', 'status');
    vp.append(poster, status);
    pane.append(vp);
    if (this.id === 'patches' || this.id === 'editing') {
      const input = this.data.references[this.id === 'editing' ? i - 1 : i];
      if (input) pane.append(reference(input, ''));
    }
    const caption = document.createElement('h3');
    caption.textContent = title;
    pane.append(caption);
    if (this.gallery) {
      const refs = document.createElement('div');
      refs.className = 'references';
      const source = model.generated ? 'Generated normal reference' : 'Source normal reference';
      refs.append(reference({url:model.references[0], label:title + ' · Color reference'}, 'Color'),
        reference({url:model.references[1], label:title + ' · ' + source}, 'Normals'));
      pane.append(refs);
    }
    this.el.querySelector('.viewers').append(pane);
    return {model, label, pane, vp, status, poster};
  }

  select(i) {
    this.selected = i;
    if (this.magnifying) this.placeLens(this.items[i], .5, .5);
    this.items.forEach(({label, pane}, j) => {
      label.setAttribute('aria-pressed', i === j);
      pane.classList.toggle('selected', i === j);
    });
    this.dirty = true;
  }

  resetPose() {
    this.position = new THREE.Vector3().fromArray(this.data.camera.position);
    this.target = new THREE.Vector3().fromArray(this.data.camera.target);
  }

  motion(type) {
    this.motionType = type;
    const spinning = type === 'spin';
    this.spin.innerHTML = spinning ? icon('pause') + ' Pause' : icon('orbit') + ' Rotate';
    this.spin.setAttribute('aria-pressed', spinning);
    this.light.setAttribute('aria-pressed', type === 'light');
  }

  load() {
    for (const item of this.items) {
      if (!item.ticket) this.loadItem(item);
    }
  }

  async loadItem(item) {
    const ticket = item.ticket = Symbol();
    try {
      item.status.textContent = 'Loading 3D…';
      const gltf = await loader.loadAsync(item.model.url);
      if (ticket !== item.ticket) return dispose(gltf.scene);
      this.init(item, gltf.scene);
      item.status.textContent = '';
      this.updateMode();
    } catch (err) {
      if (ticket !== item.ticket) return;
      console.warn(err);
      item.status.textContent = '3D unavailable';
    }
  }

  release(items = this.items) {
    if (items.includes(this.focusPane)) this.lens.hidden = true;
    for (const p of items) {
      p.ticket = null;
      p.resize?.disconnect();
      p.controls?.dispose();
      p.vp.onkeydown = null;
      if (p.root) dispose(p.root, p.records);
      if (p.renderer) {
        p.renderer.dispose();
        p.renderer.forceContextLoss();
        p.renderer.domElement.remove();
      }
      p.poster.hidden = false;
      p.status.textContent = '';
      p.resize = p.controls = p.root = p.records = p.renderer = p.camera = p.scene = p.lights = null;
    }
  }

  init(p, root) {
    const renderer = p.renderer = new THREE.WebGLRenderer({antialias:true, alpha:true});
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1;
    renderer.setClearColor(0xffffff, 0);
    const canvas = renderer.domElement;
    p.vp.prepend(canvas);
    const scene = p.scene = new THREE.Scene();
    const lighting = this.data.lighting;
    scene.add(new THREE.AmbientLight(0xffffff, lighting?.ambient ?? 2));
    const addLight = (parent, [intensity, position]) => {
      const light = new THREE.DirectionalLight(0xffffff, intensity);
      light.position.set(...position);
      parent.add(light);
    };
    for (const light of lighting?.fixed || []) addLight(scene, [light.intensity, light.position]);
    p.lights = new THREE.Group();
    scene.add(p.lights);
    const moving = lighting ? lighting.moving.map(l => [l.intensity, l.position])
      : [[5,[3,4,2]], [3.5,[-3,-4,2]], [2.5,[0,5,-5]]];
    for (const light of moving) addLight(p.lights, light);
    const wrapper = p.root = new THREE.Group();
    if (p.model.matrix) {
      wrapper.matrix.fromArray(p.model.matrix);
      wrapper.matrixAutoUpdate = false;
    }
    wrapper.add(root);
    if (this.gallery) {
      // Retain the authored orientation and fit individual objects to one orbit.
      wrapper.updateMatrixWorld(true);
      const bounds = new THREE.Box3().setFromObject(wrapper, true);
      const center = bounds.getCenter(new THREE.Vector3());
      let radius = 0;
      const point = new THREE.Vector3();
      wrapper.traverse(node => {
        if (!node.isMesh) return;
        const vertices = node.geometry.attributes.position;
        for (let i = 0; i < vertices.count; i++) {
          point.fromBufferAttribute(vertices, i).applyMatrix4(node.matrixWorld);
          radius = Math.max(radius, point.distanceTo(center));
        }
      });
      wrapper.matrix.premultiply(new THREE.Matrix4().makeTranslation(...center.negate().toArray()));
      const scale = .507 / radius;
      wrapper.matrix.premultiply(new THREE.Matrix4().makeScale(scale,scale,scale));
      wrapper.matrixWorldNeedsUpdate = true;
    }
    scene.add(wrapper);
    p.records = prepare(root);
    const camera = p.camera = new THREE.PerspectiveCamera(this.data.camera.fov_degrees, 1, .001, 200);
    camera.position.copy(this.position);
    camera.up.fromArray(this.data.camera.up);
    const controls = p.controls = new OrbitControls(camera, canvas);
    controls.target.copy(this.target);
    controls.minDistance = .2;
    controls.maxDistance = 10;
    controls.zoomSpeed = .8;
    controls.update();
    // A normal wheel or vertical touch gesture should still scroll the page.
    canvas.addEventListener('wheel', e => {
      if (!e.ctrlKey && !e.metaKey && !this.el.matches(':fullscreen, .maximized')) {
        e.stopImmediatePropagation();
      }
    }, {capture:true, passive:true});
    controls.addEventListener('start', () => this.motion(null));
    controls.addEventListener('change', () => {
      if (this.syncing) return;
      this.position.copy(camera.position);
      this.target.copy(controls.target);
      this.sync(p);
    });
    this.bindLens(canvas, p);
    p.vp.onkeydown = e => {
      if (this.lensKey(e, p)) return;
      if (!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','=','-'].includes(e.key)) return;
      e.preventDefault();
      this.motion(null);
      const s = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
      if (e.key === 'ArrowLeft') s.theta -= .12;
      if (e.key === 'ArrowRight') s.theta += .12;
      if (e.key === 'ArrowUp') s.phi -= .12;
      if (e.key === 'ArrowDown') s.phi += .12;
      if (e.key === '+' || e.key === '=') s.radius *= .9;
      if (e.key === '-') s.radius *= 1.1;
      camera.position.setFromSpherical(s.makeSafe()).add(controls.target);
      controls.update();
    };
    p.resize = new ResizeObserver(() => {
      const w = p.vp.clientWidth, h = p.vp.clientHeight;
      if (!w || !h || !p.renderer) return;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      if (this.single) camera.zoom = Math.min(1.34, 1.05 * camera.aspect);
      if (this.id === "editing") camera.zoom = 1.26;
      camera.updateProjectionMatrix();
      this.dirty = true;
    });
    p.resize.observe(p.vp);
  }

  sync(source) {
    this.syncing = true;
    for (const p of this.items) {
      if (p === source || !p.controls) continue;
      p.camera.position.copy(this.position);
      p.controls.target.copy(this.target);
      p.controls.update();
    }
    this.syncing = false;
    this.dirty = true;
  }

  updateMode() {
    const mode = this.mode.value;
    const on = this.normal.checked;
    this.normal.disabled = !['3','16','11'].includes(mode);
    for (const p of this.items) {
      if (!p.records) continue;
      apply(p.records, on ? mode : ({3:'9',16:'17'}[mode] || mode));
      if (mode === '11') {
        for (const rec of p.records) rec.maps.forEach((map, i) => {
          const next = on ? rec.sources[i].normalMap : null;
          if (map['11'].normalMap !== next) {
            map['11'].normalMap = next;
            map['11'].needsUpdate = true;
          }
        });
      }
    }
    this.dirty = true;
  }

  draw(dt) {
    if (!this.visible || !this.items.some(p => p.camera)) return;
    if (this.motionType === 'spin') {
      // Rock the fish so its scales stay visible. The other groups orbit fully.
      const turn = this.single ? .65 * (Math.sin(this.time * .48) - Math.sin((this.time + dt) * .48)) : -.25 * dt;
      this.time += dt;
      this.position.sub(this.target).applyAxisAngle(THREE.Object3D.DEFAULT_UP, turn).add(this.target);
      this.sync();
    } else if (this.motionType === 'light') {
      this.angle += dt * .6;
      this.range.value = ((THREE.MathUtils.radToDeg(this.angle) + 540) % 360) - 180;
      this.dirty = true;
    }
    if (!this.dirty) return;
    for (const [i, p] of this.items.entries()) {
      if (!p.camera || (!this.gallery && narrow.matches && i !== this.selected)) continue;
      p.lights.rotation.y = this.angle;
      if (this.magnifying && p === this.focusPane) this.drawLens(p);
      p.renderer.render(p.scene, p.camera);
      p.poster.hidden = true;
    }
    this.dirty = false;
  }
}

const groups = [...document.querySelectorAll('.demo')].map(el => new Group(el));
let last = performance.now();
function draw(t) {
  requestAnimationFrame(draw);
  const dt = Math.min((t - last) / 1000, .1);
  last = t;
  if (document.hidden || dialog.open) return;
  for (const group of groups) group.draw(dt);
}
requestAnimationFrame(draw);
window.supplementViewer = {groups};

// The baseline video contains its own synchronized camera and lighting passes.
const video = document.querySelector('#baseline-video');
const videoSelect = document.querySelector('#baseline-example');
const videoStatus = document.querySelector('#video-status');
let phaseRequest = 0;
for (const v of cfg.baseline_videos) videoSelect.add(new Option(v.label, v.id));

function chooseVideo() {
  ++phaseRequest;
  const v = cfg.baseline_videos.find(v => v.id === videoSelect.value);
  video.pause();
  video.poster = v.poster + '?v=platecamera2';
  video.src = v.url + '?v=platecamera2';
  video.setAttribute('aria-label', v.label + ' comparison');
  videoStatus.textContent = '';
  document.querySelector('#baseline-references').replaceChildren(
    reference(v.references[0], 'Color'), reference(v.references[1], 'Generated normals')
  );
  video.load();
}
videoSelect.onchange = chooseVideo;
chooseVideo();

async function playPhase(time) {
  const request = ++phaseRequest;
  video.pause();
  try {
    // Before metadata arrives, currentTime sets the default playback start.
    video.currentTime = time;
    await video.play();
    videoStatus.textContent = '';
  } catch {
    if (request === phaseRequest) videoStatus.textContent = 'Press play on the video to start.';
  }
}
document.querySelector('#play-rotation').onclick = () => playPhase(0);
document.querySelector('#play-relighting').onclick = () => playPhase(6);
document.querySelector('#video-fullscreen').onclick = async () => {
  try {
    if (video.requestFullscreen) await video.requestFullscreen();
    else video.webkitEnterFullscreen();
  } catch {
    videoStatus.textContent = 'Use the video fullscreen control.';
  }
};
video.addEventListener('error', () => { videoStatus.textContent = 'Could not load the video.'; });
