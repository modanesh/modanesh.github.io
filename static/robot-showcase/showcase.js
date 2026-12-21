import * as THREE from './vendor/three.module.min.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { MeshoptDecoder } from './vendor/meshopt_decoder.module.js';
import { addMount, addWorkbench, makeSimulation, floorNameTag, FLOOR_FONT } from './simulation.js';
import { createPose } from './pose.js';

const viewport = document.querySelector('[data-robot-viewport]');
const status = document.querySelector('[data-world-status]');
const label = document.querySelector('[data-world-label]');
const sceneTitle = document.getElementById('robot-home-title');
const reset = document.querySelector('[data-world-reset]');
const help = document.querySelector('[data-world-help]');
const workPanel = document.querySelector('[data-world-work]');
const workTitle = workPanel.querySelector('[data-world-work-name]');
const workClose = workPanel.querySelector('[data-world-work-close]');
const workLists = new Map([...workPanel.querySelectorAll('[data-world-work-for]')]
    .map(list => [list.dataset.worldWorkFor, list]));
const buttons = new Map([...document.querySelectorAll('[data-robot]')].map(button => [button.dataset.robot, button]));
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const touch = matchMedia('(pointer: coarse)');
const clamp = THREE.MathUtils.clamp;

// Positions are in metres, with native-scale meshes and mounts for the stationary arms.
const placements = {
    panda: { x: -3.05, z: -.20, yaw: -.03, angle: -.26, mounted: true },
    gen3: { x: -1.85, z: -1.72, yaw: -.47, angle: .30, mounted: true },
    flexiv: { x: 2.82, z: -.95, yaw: -.84, angle: .30, mounted: true },
    anymal: { x: -1.22, z: 1.22, yaw: -2.08, angle: .13 },
    go1: { x: 1.88, z: 1.55, yaw: -2.48, angle: .34 },
    h2: { x: .39, z: -.68, yaw: -1.34, angle: .32 },
    umi: { x: .70, z: 1.84, yaw: -2.92, angle: .49, bench: true },
};

function applyFinishes(part, id) {
    if (id === 'go1') {
        let link = part.parent;
        while (link && !link.name.startsWith('rig_')) link = link.parent;
        const name = link?.name ?? '';
        const body = name === 'rig_trunk';
        const calf = name.endsWith('_calf');
        const hip = name.endsWith('_hip');
        if (body || calf || hip) {
            const finish = part.material.clone();
            finish.color.set(body ? '#7b8184' : calf ? '#272b2e' : '#b9bfc2');
            finish.metalness = calf ? .18 : .50;
            finish.roughness = calf ? .56 : .36;
            part.material = finish;
        }
    }
    const finish = part.material;
    finish.envMapIntensity = finish.map ? .48 : .68;
    if (id === 'h2' && finish.color.getHex() === 0) finish.roughness = .33;
}

function report(message) {
    status.textContent = message;
    status.hidden = !message;
}

async function startWorld() {
    const { fontWeight } = getComputedStyle(document.body);
    await document.fonts.load(`${fontWeight} 140px ${FLOOR_FONT}`, sceneTitle.textContent).catch(() => []);
    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.6));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = .90;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.shadowMap.autoUpdate = false;
    const canvas = renderer.domElement;
    canvas.tabIndex = 0;
    canvas.hidden = true;
    canvas.setAttribute('aria-label',
        'Robot simulation view. Drag a robot to pose it, or use the bracket keys on a selected robot. Use arrow keys to orbit, plus and minus to zoom, and WASD to move.');
    viewport.append(canvas);

    const scene = makeSimulation(renderer, sceneTitle.textContent, fontWeight);
    const nameTagOffset = { anymal: .95 };
    for (const [id, { x, z }] of Object.entries(placements)) {
        const name = buttons.get(id)?.textContent?.trim();
        if (!name) continue;
        scene.add(floorNameTag(name, x, z + (nameTagOffset[id] ?? .55), fontWeight));
    }
    const defaultHelp = touch.matches ? 'Drag a robot to move it. Pinch to zoom.' : help.textContent;
    const camera = new THREE.PerspectiveCamera(41, 1, .06, 270);
    const models = new Map();
    const hitMeshes = [];
    const ray = new THREE.Raycaster();
    const point = new THREE.Vector3();
    const size = new THREE.Vector3();
    const workPoint = new THREE.Vector3();
    const target = new THREE.Vector3();
    const destination = new THREE.Vector3();
    const orbit = new THREE.Spherical(10, 1.39, .25);
    const aim = orbit.clone();
    const keys = new Set();
    const pointers = new Map();
    const moving = new Set();
    const dragOffset = new THREE.Vector3();
    const vertical = new THREE.Vector3();
    const controls = new Set(['w', 'a', 's', 'd', 'arrowleft', 'arrowright', 'arrowup', 'arrowdown', '+', '=', '-', '[', ']', 'home', 'escape']);

    let active = false;
    let frame = 0;
    let previousTime = 0;
    let focused;
    let hovered;
    let manualZoom = false;
    let zoomSubject;
    let nearby;
    let dismissed;
    let shown;
    let dragDistance = 0;

    function requestRender() {
        if (active && !frame) frame = requestAnimationFrame(draw);
    }

    function resetView() {
        const portrait = camera.aspect < .86;
        destination.set(.03, portrait ? .62 : .64, -.08);
        const radius = portrait ? 8.95 / camera.aspect : Math.max(7.25, 9.4 / camera.aspect);
        aim.set(clamp(radius, 7.25, 27), portrait ? 1.17 : 1.33, portrait ? .64 : .19);
        select(undefined);
        requestRender();
    }

    function closeupRadius(id, dimensions) {
        const span = Math.hypot(dimensions.x, dimensions.z) * 1.7 / Math.min(1, camera.aspect);
        return Math.max(dimensions.y * 2.1, span, id === 'umi' ? .62 : 1.72);
    }

    function select(id) {
        manualZoom = false;
        zoomSubject = undefined;
        focused = id;
        dismissed = undefined;
        help.textContent = id === 'h2' ? 'Drag H2’s torso to shift its stance, or drag either hand to move it.' : defaultHelp;
        for (const [key, button] of buttons) button.setAttribute('aria-pressed', String(key === id));
        if (!id) return;
        const { bounds, angle, model } = models.get(id);
        bounds.setFromObject(model);
        bounds.getSize(size);
        bounds.getCenter(destination);
        destination.y = Math.max(.28, destination.y);
        aim.theta = orbit.theta + Math.atan2(Math.sin(angle - orbit.theta), Math.cos(angle - orbit.theta));
        aim.phi = id === 'umi' ? 1.18 : size.y < .7 ? 1.23 : 1.36;
        aim.radius = closeupRadius(id, size);
        requestRender();
    }

    function resetScene() {
        moving.clear();
        for (const { pose } of models.values()) pose.reset();
        renderer.shadowMap.needsUpdate = true;
        resetView();
    }

    function poseRobot(id, mesh, dx, dy) {
        if (!id) return;
        const { pose, bounds } = models.get(id);
        bounds.getCenter(dragOffset);
        const distance = camera.position.distanceTo(dragOffset);
        const metresPerPixel = 2 * distance * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / canvas.clientHeight;
        dragOffset.setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(dx * metresPerPixel);
        vertical.setFromMatrixColumn(camera.matrixWorld, 1);
        dragOffset.addScaledVector(vertical, -dy * metresPerPixel);
        pose.drag(mesh, dragOffset, dx, dy);
        moving.add(pose);
        requestRender();
    }

    function rotate(horizontal, vertical) {
        aim.theta += horizontal;
        aim.phi = clamp(aim.phi + vertical, .53, 1.56);
        requestRender();
    }

    function zoom(factor, position) {
        if (!focused && factor < 1) {
            manualZoom = true;
            const subject = position && meshAt(position)?.userData.robot;
            if (subject) zoomSubject = subject;
            if (zoomSubject) {
                models.get(zoomSubject).bounds.getCenter(workPoint);
                destination.lerp(workPoint, Math.min(.30, 1 - factor));
            }
        }
        aim.radius = clamp(aim.radius * factor, .43, 31);
        requestRender();
    }

    function closeupScore(id) {
        const { bounds } = models.get(id);
        bounds.getCenter(workPoint);
        const distance = workPoint.distanceTo(camera.position);
        workPoint.project(camera);
        if (Math.abs(workPoint.x) > .87 || Math.abs(workPoint.y) > .85 || workPoint.z < -1 || workPoint.z > 1) return Infinity;
        if (distance > closeupRadius(id, bounds.getSize(size)) * (id === nearby ? 1.36 : 1.23)) return Infinity;
        return workPoint.x ** 2 + workPoint.y ** 2;
    }

    function updateWork() {
        let id;
        if (focused) {
            if (closeupScore(focused) < Infinity) id = focused;
        } else if (manualZoom) {
            if (zoomSubject && closeupScore(zoomSubject) < Infinity) {
                id = zoomSubject;
            } else {
                let best = Infinity;
                for (const key of models.keys()) {
                    const score = closeupScore(key);
                    if (score >= best) continue;
                    best = score;
                    id = key;
                }
            }
        }
        if (id !== nearby) {
            nearby = id;
            dismissed = undefined;
        }
        showWork(id === dismissed ? undefined : id);
    }

    function showWork(id) {
        if (id === shown) return;
        if (shown) workLists.get(shown).hidden = true;
        shown = id;
        workPanel.hidden = !shown;
        if (shown) {
            workTitle.textContent = buttons.get(shown).textContent;
            workLists.get(shown).hidden = false;
        }
    }

    function dismissWork() {
        if (!shown) return;
        const returnTo = buttons.get(shown);
        dismissed = shown;
        showWork(undefined);
        returnTo.focus({ preventScroll: true });
    }

    workClose.addEventListener('click', dismissWork);
    workPanel.addEventListener('keydown', event => {
        if (event.key === 'Escape') dismissWork();
    });

    function move(forward, sideways, amount) {
        const sin = Math.sin(aim.theta);
        const cos = Math.cos(aim.theta);
        destination.x = clamp(destination.x + (sideways * cos - forward * sin) * amount, -11, 11);
        destination.z = clamp(destination.z - (sideways * sin + forward * cos) * amount, -11, 11);
        if (focused || manualZoom) select(undefined);
    }

    function draw(time) {
        frame = 0;
        const elapsed = previousTime ? Math.min(.05, (time - previousTime) / 1000) : .016;
        previousTime = time;
        if (keys.size) {
            move(Number(keys.has('w')) - Number(keys.has('s')),
                Number(keys.has('d')) - Number(keys.has('a')), elapsed * 4.3);
        }
        if (moving.size) {
            const poseBlend = reducedMotion.matches ? 1 : 1 - Math.exp(-elapsed * 16);
            for (const pose of moving) {
                if (pose.step(poseBlend)) renderer.shadowMap.needsUpdate = true;
                else moving.delete(pose);
            }
        }
        const blend = reducedMotion.matches ? 1 : 1 - Math.exp(-elapsed * 9);
        target.lerp(destination, blend);
        orbit.theta = THREE.MathUtils.lerp(orbit.theta, aim.theta, blend);
        orbit.phi = THREE.MathUtils.lerp(orbit.phi, aim.phi, blend);
        orbit.radius = THREE.MathUtils.lerp(orbit.radius, aim.radius, blend);
        camera.position.setFromSpherical(orbit).add(target);
        camera.position.y = Math.max(.18, camera.position.y);
        camera.lookAt(target);
        renderer.render(scene, camera);
        updateLabel();
        updateWork();
        if (moving.size || keys.size || target.distanceToSquared(destination) > .00001 || Math.abs(orbit.theta - aim.theta) > .001 ||
            Math.abs(orbit.phi - aim.phi) > .001 || Math.abs(orbit.radius - aim.radius) > .006) requestRender();
        else previousTime = 0;
    }

    function updateLabel() {
        const id = hovered || focused;
        if (!id) {
            label.hidden = true;
            return;
        }
        const { bounds } = models.get(id);
        bounds.getCenter(point);
        point.y = bounds.max.y + .075;
        point.project(camera);
        label.hidden = Math.abs(point.x) > .93 || point.y < -.72 || point.y > .78 || point.z > 1;
        if (label.hidden) return;
        label.textContent = buttons.get(id).textContent;
        label.style.left = `${(point.x + 1) * 50}%`;
        label.style.top = `${(1 - point.y) * 50}%`;
    }

    function meshAt(event) {
        const bounds = canvas.getBoundingClientRect();
        ray.setFromCamera({
            x: ((event.clientX - bounds.left) / bounds.width) * 2 - 1,
            y: 1 - ((event.clientY - bounds.top) / bounds.height) * 2,
        }, camera);
        return ray.intersectObjects(hitMeshes, false)[0]?.object;
    }

    function pinchDistance() {
        const [a, b] = pointers.values();
        return Math.hypot(a.x - b.x, a.y - b.y);
    }

    canvas.addEventListener('pointerdown', event => {
        if (!active || event.button !== 0) return;
        if (!pointers.size) dragDistance = 0;
        canvas.focus({ preventScroll: true });
        canvas.setPointerCapture(event.pointerId);
        pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, mesh: meshAt(event) });
        hovered = undefined;
        canvas.style.cursor = '';
        updateLabel();
    });
    canvas.addEventListener('pointermove', event => {
        const previous = pointers.get(event.pointerId);
        if (!previous) {
            if (event.pointerType === 'mouse' && active) {
                hovered = meshAt(event)?.userData.robot;
                canvas.style.cursor = hovered ? 'move' : '';
                updateLabel();
            }
            return;
        }
        const dx = event.clientX - previous.x;
        const dy = event.clientY - previous.y;
        const pinching = pointers.size === 2;
        const initial = pinching ? pinchDistance() : 0;
        previous.x = event.clientX;
        previous.y = event.clientY;
        dragDistance += Math.hypot(dx, dy);
        if (pinching) {
            dragDistance = Math.max(dragDistance, 6);
            if (initial > 0) {
                const [a, b] = pointers.values();
                zoom(initial / Math.max(4, pinchDistance()), { clientX: (a.x + b.x) / 2, clientY: (a.y + b.y) / 2 });
            }
        } else if (pointers.size === 1 && dragDistance > 4) {
            if (previous.mesh) {
                poseRobot(previous.mesh.userData.robot, previous.mesh, dx, dy);
            } else {
                rotate(-dx * .007, -dy * .005);
            }
        }
    });
    canvas.addEventListener('pointerup', event => {
        if (pointers.size === 1 && dragDistance <= 5) {
            const id = pointers.get(event.pointerId)?.mesh?.userData.robot;
            if (id) select(id);
        }
    });
    canvas.addEventListener('lostpointercapture', event => pointers.delete(event.pointerId));
    canvas.addEventListener('pointerleave', () => {
        hovered = undefined;
        updateLabel();
    });
    canvas.addEventListener('wheel', event => {
        if (!active || event.ctrlKey) return;
        event.preventDefault();
        zoom(Math.exp(clamp(event.deltaY, -100, 100) * .0027), event);
    }, { passive: false });

    canvas.addEventListener('keydown', event => {
        const key = event.key.toLowerCase();
        if (!active || !controls.has(key) || event.altKey || event.ctrlKey || event.metaKey) return;
        event.preventDefault();
        if ('wasd'.includes(key)) {
            keys.add(key);
            requestRender();
            return;
        }
        switch (key) {
            case 'arrowleft': rotate(-.135, 0); break;
            case 'arrowright': rotate(.135, 0); break;
            case 'arrowup': rotate(0, -.115); break;
            case 'arrowdown': rotate(0, .115); break;
            case '+':
            case '=': zoom(.85); break;
            case '-': zoom(1.18); break;
            case '[': poseRobot(focused, undefined, -12, 9); break;
            case ']': poseRobot(focused, undefined, 12, -9); break;
            case 'home': resetScene(); break;
            case 'escape': resetView(); break;
        }
    });
    canvas.addEventListener('keyup', event => keys.delete(event.key.toLowerCase()));
    canvas.addEventListener('blur', () => keys.clear());
    reset.addEventListener('click', resetScene);
    for (const [id, button] of buttons) {
        button.addEventListener('click', () => focused === id ? resetView() : select(id));
        button.addEventListener('keydown', event => {
            if (event.key !== '[' && event.key !== ']') return;
            event.preventDefault();
            if (focused !== id) select(id);
            const direction = event.key === '[' ? -1 : 1;
            poseRobot(id, undefined, direction * 12, direction * -9);
        });
    }

    function resize() {
        if (!viewport.clientWidth || !viewport.clientHeight) return;
        const wasPortrait = camera.aspect < .86;
        camera.aspect = viewport.clientWidth / viewport.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(viewport.clientWidth, viewport.clientHeight, false);
        if (!focused && (!active || wasPortrait !== (camera.aspect < .86))) resetView();
        requestRender();
    }
    new ResizeObserver(resize).observe(viewport);
    resize();

    function setActive(value) {
        active = value;
        canvas.hidden = !value;
        help.hidden = reset.hidden = !value;
        if (!value) {
            label.hidden = true;
            showWork(undefined);
        }
        for (const [id, button] of buttons) button.disabled = !value || !models.has(id);
    }

    canvas.addEventListener('webglcontextlost', event => {
        event.preventDefault();
        setActive(false);
        keys.clear();
        if (frame) cancelAnimationFrame(frame);
        frame = 0;
        report('The 3D scene is temporarily unavailable.');
    });
    canvas.addEventListener('webglcontextrestored', () => {
        setActive(true);
        renderer.shadowMap.needsUpdate = true;
        report('');
        requestRender();
    });

    const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
    return Promise.allSettled([...buttons.keys()].map(async id => {
        const { x, z, yaw, angle, mounted, bench } = placements[id];
        const { scene: model } = await loader.loadAsync(new URL(`robots/${id}.glb`, import.meta.url).href);
        const y = mounted ? addMount(scene, x, z) : bench ? addWorkbench(scene, x, z) : 0;
        model.position.set(x, y, z);
        model.rotation.y = yaw;
        scene.add(model);
        const bounds = new THREE.Box3().setFromObject(model);
        model.traverse(part => {
            if (!part.isMesh) return;
            applyFinishes(part, id);
            part.castShadow = true;
            part.receiveShadow = true;
            part.userData.robot = id;
            hitMeshes.push(part);
        });
        models.set(id, { model, bounds, angle, pose: createPose(model, id) });
    })).then(results => {
        if (!models.size) throw new Error('No robot models could be loaded.');
        resetView();
        orbit.copy(aim);
        target.copy(destination);
        renderer.shadowMap.needsUpdate = true;
        setActive(true);
        draw(performance.now());
        return results.every(result => result.status === 'fulfilled');
    });
}

const loading = setTimeout(() => report('Loading the 3D scene…'), 300);
Promise.resolve().then(startWorld).then(
    complete => report(complete ? '' : 'Some robot models could not load.'),
    error => {
        report('3D controls are unavailable in this browser.');
        console.info('Robot landscape unavailable.', error);
    },
).finally(() => clearTimeout(loading));
