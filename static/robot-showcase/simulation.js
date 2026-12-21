import * as THREE from './vendor/three.module.min.js';

const hull = new THREE.MeshStandardMaterial({ color: '#414b53', metalness: .58, roughness: .44 });
const foot = new THREE.MeshStandardMaterial({ color: '#30383d', roughness: .67 });
const worktop = new THREE.MeshStandardMaterial({ color: '#6b7377', metalness: .20, roughness: .54 });

function metalPart(scene, size, position, material) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
    mesh.position.set(...position);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
}

export function addMount(scene, x, z) {
    metalPart(scene, [.59, .055, .57], [x, .0275, z], foot);
    metalPart(scene, [.29, .35, .29], [x, .23, z], hull);
    metalPart(scene, [.39, .038, .39], [x, .424, z], worktop);
    return .443;
}

export function addWorkbench(scene, x, z) {
    metalPart(scene, [.63, .045, .41], [x, .44, z], worktop);
    for (const side of [-1, 1]) {
        const edge = x + side * .26;
        metalPart(scene, [.045, .055, .38], [edge, .29, z], hull);
        for (const end of [-1, 1]) {
            metalPart(scene, [.038, .41, .038], [edge, .205, z + end * .155], hull);
        }
    }
    return .4625;
}

function makeFloor() {
    const finish = new THREE.MeshStandardMaterial({
        color: '#5c6872',
        roughness: .83,
        metalness: .16,
    });
    finish.onBeforeCompile = shader => {
        shader.vertexShader = shader.vertexShader.replace('#include <common>',
            '#include <common>\nvarying vec2 floorPoint;');
        shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>',
            '#include <begin_vertex>\nfloorPoint = (modelMatrix * vec4(transformed, 1.0)).xz;');
        shader.fragmentShader = shader.fragmentShader.replace('#include <common>',
            `#include <common>
            varying vec2 floorPoint;
            float grain(vec2 p) {
                return fract(sin(dot(p, vec2(27.13, 41.27))) * 43758.54);
            }`);
        shader.fragmentShader = shader.fragmentShader.replace('#include <color_fragment>',
            `#include <color_fragment>
            vec2 p = floorPoint;
            vec2 cell = p / .8;
            float checker = mod(floor(cell.x) + floor(cell.y), 2.0);
            vec2 edge = min(fract(cell), 1.0 - fract(cell));
            vec2 aa = fwidth(cell);
            float seam = 1.0 - min(smoothstep(.003, .007 + aa.x, edge.x),
                                   smoothstep(.003, .007 + aa.y, edge.y));
            float fade = 1.0 - smoothstep(8.0, 30.0, length(p));
            diffuseColor.rgb *= 1.0 + fade * (.13 * (checker - .5) - .13 * seam);
            diffuseColor.rgb *= .98 + .045 * grain(floor(p * 150.0));
            vec2 perimeter = abs(p - vec2(0, .15)) - vec2(5.2, 3.45);
            float bay = abs(max(perimeter.x, perimeter.y));
            float line = 1.0 - smoothstep(.014, .027 + fwidth(bay), bay);
            vec3 lineColor = vec3(.39, .38, .32);
            diffuseColor.rgb = mix(diffuseColor.rgb, lineColor, .45 * line);
            `);
    };
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(160, 160).rotateX(-Math.PI / 2), finish);
    floor.receiveShadow = true;
    return floor;
}

// Softbox reflections give the CAD materials a visible specular response.
function makeReflections(renderer) {
    const studio = new THREE.Scene();
    studio.background = new THREE.Color('#5b676e');
    const boxes = [
        [[6, .04, 3], [0, 5, 0], [4, 4, 4]],
        [[.08, 4, 6], [-5, 2.2, 0], [2.9, 3.3, 3.7]],
        [[2.5, 4, .08], [1.5, 2, -6], [2.7, 2.5, 2.2]],
    ];
    for (const [size, position, tint] of boxes) {
        metalPart(studio, size, position, new THREE.MeshBasicMaterial({
            color: new THREE.Color().setRGB(...tint),
        }));
    }
    const generator = new THREE.PMREMGenerator(renderer);
    const reflection = generator.fromScene(studio, .035, .1, 30);
    generator.dispose();
    studio.traverse(object => {
        if (!object.isMesh) return;
        object.geometry.dispose();
        object.material.dispose();
    });
    return reflection.texture;
}

export const FLOOR_FONT = '"Garamond", "Apple Garamond", "Book Antiqua", "Palatino Linotype", Georgia, serif';

function floorLettering(text, fontWeight, {
    fontSize = 140,
    planeWidth = 2.85,
    opacity = .83,
    position = [.46, .001, 2.61],
    color = '#d9d8ce',
} = {}) {
    const canvas = document.createElement('canvas');
    canvas.width = 1536;
    canvas.height = 256;
    const context = canvas.getContext('2d');
    context.font = `${fontWeight} ${fontSize}px ${FLOOR_FONT}`;
    const scale = Math.min(1, (canvas.width - 42) / context.measureText(text).width);
    context.font = `${fontWeight} ${fontSize * scale}px ${FLOOR_FONT}`;
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillStyle = color;
    context.fillText(text, canvas.width / 2, canvas.height / 2);

    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 8;
    texture.generateMipmaps = false;
    texture.minFilter = THREE.LinearFilter;
    const paint = new THREE.Mesh(
        new THREE.PlaneGeometry(planeWidth, planeWidth * canvas.height / canvas.width).rotateX(-Math.PI / 2),
        new THREE.MeshStandardMaterial({
            map: texture, transparent: true, opacity, roughness: .94, depthWrite: false,
            polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
        }),
    );
    paint.position.set(...position);
    paint.receiveShadow = true;
    return paint;
}

// A small nameplate painted on the floor near a robot's feet.
export function floorNameTag(text, x, z, fontWeight) {
    return floorLettering(text, fontWeight, {
        fontSize: 130,
        planeWidth: 1.9,
        opacity: 1,
        position: [x, .015, z],
    });
}

export function makeSimulation(renderer, title, fontWeight) {
    const scene = new THREE.Scene();
    const backdrop = new THREE.Color('#4e5b66');
    scene.background = backdrop;
    scene.fog = new THREE.FogExp2(backdrop, .046);
    scene.environment = makeReflections(renderer);
    scene.add(makeFloor(), floorLettering(title, fontWeight, {
        position: [.46, .001, 2.9],
        color: '#111111',
    }));

    scene.add(new THREE.HemisphereLight('#e9effa', '#83919a', 1.1));
    const key = new THREE.DirectionalLight('#fff4e3', 1.95);
    key.position.set(-4.5, 8, 4);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -8, right: 8, top: 7, bottom: -7, near: 1, far: 25 });
    key.shadow.bias = -.00015;
    key.shadow.normalBias = .005;
    scene.add(key);

    const fill = new THREE.DirectionalLight('#d8e9fa', 1.2);
    fill.position.set(4, 3, -5);
    scene.add(fill);
    return scene;
}
