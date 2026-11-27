import * as THREE from './vendor/three.module.min.js';
import { OBB } from './vendor/OBB.js';

const { Vector3, Box3, Matrix3, Matrix4, Quaternion, MathUtils } = THREE;
const { clamp } = MathUtils;
const manipulatorTips = { panda: 'rig_hand', gen3: 'rig_tool', flexiv: 'rig_tool' };
const floorClearance = -.0005;

export function createPose(model, id) {
    model.updateMatrixWorld(true);
    const joints = readJoints(model);
    let control;
    if (id === 'umi') {
        control = makeGripper(model, joints);
    } else if (id === 'h2') {
        control = makeHumanoid(model, joints);
    } else if (id === 'go1' || id === 'anymal') {
        control = makeStance(model, joints, id);
    } else {
        control = makeReaching(model, joints, id);
    }
    return {
        drag: control.drag,
        step: control.step,
        reset() {
            for (const joint of joints.values()) joint.set(0);
            control.reset();
            model.updateMatrixWorld(true);
        },
    };
}

function readJoints(model) {
    const joints = new Map();
    model.traverse(node => {
        const settings = node.userData.poseJoint;
        if (!settings || settings.min === settings.max) return;
        const axis = new Vector3(...settings.axis).normalize();
        const pivot = new Vector3(...settings.pivot);
        const position = node.position.clone();
        const orientation = node.quaternion.clone();
        const correction = new Vector3();
        const rotation = new Quaternion();
        const joint = {
            node, axis, pivot, settings, value: 0,
            set(value) {
                joint.value = clamp(value, settings.min, settings.max);
                if (settings.kind === 'slide') {
                    node.position.copy(position).addScaledVector(correction.copy(axis).applyQuaternion(orientation), joint.value);
                } else {
                    rotation.setFromAxisAngle(axis, joint.value);
                    node.quaternion.copy(orientation).multiply(rotation);
                    correction.copy(pivot).applyQuaternion(rotation).negate().add(pivot).applyQuaternion(orientation);
                    node.position.copy(position).add(correction);
                }
            },
        };
        joints.set(settings.name, joint);
    });
    return joints;
}

function meshBounds(node, reference) {
    const bounds = new Box3();
    const inverse = reference.matrixWorld.clone().invert();
    const vertex = new Vector3();
    const matrix = new Matrix4();
    node.traverse(mesh => {
        if (!mesh.isMesh) return;
        matrix.multiplyMatrices(inverse, mesh.matrixWorld);
        const positions = mesh.geometry.attributes.position;
        for (let i = 0; i < positions.count; i++) {
            bounds.expandByPoint(vertex.fromBufferAttribute(positions, i).applyMatrix4(matrix));
        }
    });
    return bounds;
}

function makeGripper(model, joints) {
    const left = joints.get('left_finger_joint');
    const right = joints.get('right_finger_joint');
    const gap = meshBounds(right.node, model).min.x - meshBounds(left.node, model).max.x;
    // Source travel exceeds the clearance between the opposing pads.
    const closed = Math.min(left.settings.max, right.settings.max, (gap - .004) / 2);
    const open = Math.max(left.settings.min, right.settings.min, -.013);
    let desired = 0;
    return {
        drag(_mesh, _offset, dx, dy) {
            desired = clamp(desired + (dx - dy) * .00025, open, closed);
        },
        step(blend) {
            const delta = desired - left.value;
            if (Math.abs(delta) < .000025) return false;
            const value = left.value + delta * blend;
            left.set(value);
            right.set(value);
            model.updateMatrixWorld(true);
            return true;
        },
        reset() { desired = 0; },
    };
}

function ancestors(node, available, stop) {
    const chain = [];
    for (let part = node; part && part !== stop; part = part.parent) {
        const joint = available.get(part);
        if (joint?.settings.kind === 'hinge') chain.push(joint);
    }
    return chain;
}

function makeReaching(model, joints, id) {
    const available = new Map([...joints.values()].map(joint => [joint.node, joint]));
    const node = model.getObjectByName(manipulatorTips[id]);
    const chain = ancestors(node, available, model);
    const target = makeReachTarget(model, node, chain, makeCollisionGuard(model, available), .21);
    return {
        drag(_mesh, offset) { target.drag(offset); },
        step: target.step,
        reset: target.reset,
    };
}

function makeReachTarget(model, node, chain, guard, radius) {
    const anchor = meshBounds(node, node).getCenter(new Vector3());
    const rest = node.localToWorld(anchor.clone());
    const origin = rest.clone();
    const desired = rest.clone();
    const filtered = rest.clone();
    const stepTarget = new Vector3();
    const displacement = new Vector3();

    return {
        rebase() {
            node.localToWorld(origin.copy(anchor));
            desired.copy(origin);
            filtered.copy(origin);
        },
        drag(offset) {
            displacement.copy(desired).add(offset).sub(origin).clampLength(0, radius);
            desired.copy(origin).add(displacement);
        },
        step(blend) {
            if (desired.distanceToSquared(filtered) < .00000009) return false;
            stepTarget.copy(filtered).lerp(desired, blend);
            const previous = chain.map(joint => joint.value);
            solvePoint(node, anchor, chain, stepTarget, 6);
            if (!guard()) {
                for (let i = 0; i < chain.length; i++) chain[i].set(previous[i]);
                model.updateMatrixWorld(true);
                desired.copy(filtered);
                return false;
            }
            filtered.copy(stepTarget);
            return chain.some((joint, i) => Math.abs(joint.value - previous[i]) > .0001);
        },
        reset() {
            origin.copy(rest);
            desired.copy(rest);
            filtered.copy(rest);
        },
    };
}

function makeHumanoid(model, joints) {
    const change = (name, value) => joints.get(name + '_joint').set(value);
    const ground = model.position.clone();
    const inverseFacing = model.quaternion.clone().invert();
    const available = new Map([...joints.values()].map(joint => [joint.node, joint]));
    const feet = ['left', 'right'].map(side => {
        const pitch = joints.get(side + '_ankle_pitch_joint');
        const roll = joints.get(side + '_ankle_roll_joint');
        const node = pitch.node;
        const anchor = pitch.pivot;
        const normal = new Vector3(0, 1, 0).applyQuaternion(node.getWorldQuaternion(new Quaternion()).invert());
        return {
            node, anchor, normal, points: collectSole(node),
            rest: node.localToWorld(anchor.clone()), ankles: [pitch, roll],
            leg: ancestors(roll.node.parent, available, model),
            knee: joints.get(side + '_knee_joint'),
            hip: joints.get(side + '_hip_pitch_joint'),
        };
    });
    const guard = makeCollisionGuard(model, available);
    const hands = Object.fromEntries(['left', 'right'].map(side => {
        const hand = model.getObjectByName('rig_' + side + '_hand_link');
        const chain = ancestors(hand, available, model).filter(joint => joint.settings.name.startsWith(side + '_'));
        return [side, makeReachTarget(model, hand, chain, guard, .25)];
    }));
    let activeHand;
    const requested = new Vector3();
    const desired = new Vector3();
    const previous = new Vector3();
    const next = new Vector3();
    const local = new Vector3();
    const target = new Vector3();
    const worldUp = new Vector3(0, 1, 0);
    const sole = new Vector3();
    const normal = new Vector3();
    const axis = new Vector3();
    const orientation = new Quaternion();
    let bend = 0;

    function levelFoot(foot) {
        for (const joint of foot.ankles) {
            sole.copy(foot.normal).applyQuaternion(foot.node.getWorldQuaternion(orientation));
            normal.crossVectors(sole, worldUp);
            axis.copy(joint.axis).applyQuaternion(joint.node.getWorldQuaternion(orientation));
            joint.set(joint.value + normal.dot(axis));
        }
    }

    function moveLeg(foot, seedDelta) {
        foot.knee.set(foot.knee.value + seedDelta);
        foot.hip.set(foot.hip.value - seedDelta * .50);
        target.copy(foot.rest);
        for (let pass = 0; pass < 5; pass++) {
            solvePoint(foot.node, foot.anchor, foot.leg, target, 7);
            levelFoot(foot);
        }
        foot.node.updateWorldMatrix(true, false);
        const bottom = minHeight(foot.node, foot.points);
        if (bottom < 0) {
            target.y += .0005 - bottom;
            solvePoint(foot.node, foot.anchor, foot.leg, target, 7);
            levelFoot(foot);
            foot.node.updateWorldMatrix(true, false);
        }
    }

    function balanceTorso(depth, sway, stride) {
        change('waist_pitch', depth * 1.35 - stride * .38);
        change('waist_roll', sway * .86);
        change('waist_yaw', sway * 1.05);
        change('head_pitch', -depth * .84);
        change('head_yaw', -sway * .78);
        change('left_shoulder_pitch', -depth * 1.20 - sway * .95);
        change('right_shoulder_pitch', -depth * 1.20 + sway * .95);
        change('left_shoulder_roll', depth * .72);
        change('right_shoulder_roll', -depth * .72);
        change('left_elbow', depth * 2.8);
        change('right_elbow', depth * 2.8);
        for (const side of ['left', 'right']) {
            change(side + '_shoulder_yaw', 0);
            change(side + '_wrist_roll', 0);
            change(side + '_wrist_pitch', 0);
            change(side + '_wrist_yaw', 0);
        }
    }

    return {
        drag(mesh, delta) {
            let hand;
            for (let node = mesh; node && node !== model; node = node.parent) {
                const side = /^rig_(left|right)_(?:hand|wrist|elbow)/.exec(node.name)?.[1];
                if (!side) continue;
                hand = hands[side];
                break;
            }
            if (hand) {
                if (hand !== activeHand) {
                    hand.rebase();
                    activeHand = hand;
                    desired.copy(model.position);
                    requested.copy(desired).sub(ground);
                }
                hand.drag(delta);
                return;
            }
            activeHand = undefined;
            requested.x = clamp(requested.x + delta.x * .49, -.11, .11);
            requested.z = clamp(requested.z + delta.z * .44, -.085, .085);
            requested.y = clamp(requested.y + delta.y * .65, -.105, 0);
            desired.set(
                requested.x,
                Math.min(requested.y, -Math.hypot(requested.x, requested.z) * .34),
                requested.z,
            ).add(ground);
        },
        step(blend) {
            if (activeHand) return activeHand.step(blend);
            if (desired.distanceToSquared(model.position) < .00000008) return false;
            const snapshot = Array.from(joints.values(), joint => [joint, joint.value]);
            previous.copy(model.position);
            next.copy(previous).lerp(desired, blend);
            local.copy(next).sub(ground).applyQuaternion(inverseFacing);
            const depth = -local.y;
            const kneeBend = Math.sqrt(depth * 9.2);
            model.position.copy(next);
            model.updateMatrixWorld(true);
            for (const foot of feet) moveLeg(foot, kneeBend - bend);
            balanceTorso(depth, local.z, local.x);
            if (!guard() || feet.some(foot => minHeight(foot.node, foot.points) < floorClearance)) {
                model.position.copy(previous);
                for (const [joint, value] of snapshot) joint.set(value);
                model.updateMatrixWorld(true);
                requested.copy(previous).sub(ground);
                desired.copy(previous);
                return false;
            }
            bend = kneeBend;
            return true;
        },
        reset() {
            activeHand = undefined;
            hands.left.reset();
            hands.right.reset();
            bend = 0;
            model.position.copy(ground);
            requested.set(0, 0, 0);
            desired.copy(ground);
        },
    };
}

function makeStance(model, joints, id) {
    const isAnymal = id === 'anymal';
    const ground = model.position.clone();
    const available = new Map([...joints.values()].map(joint => [joint.node, joint]));
    const names = isAnymal ? ['LF', 'RF', 'LH', 'RH'] : ['FL', 'FR', 'RL', 'RR'];
    const feet = names.map(name => {
        const node = model.getObjectByName(isAnymal ? 'rig_' + name + '_shank_fixed' : 'rig_' + name + '_calf');
        const points = collectSole(node);
        const anchor = new Vector3();
        const initial = minHeight(node, points);
        let count = 0;
        for (const point of points) {
            if (node.localToWorld(point.clone()).y > initial + .008) continue;
            anchor.add(point);
            count++;
        }
        anchor.divideScalar(count);
        return { node, points, anchor, rest: node.localToWorld(anchor.clone()), chain: ancestors(node, available, model) };
    });
    const guard = makeCollisionGuard(model, available);
    const desired = ground.clone();
    const proposed = new Vector3();
    const previousPosition = new Vector3();
    const offset = new Vector3();
    const target = new Vector3();

    return {
        drag(_mesh, delta) {
            offset.set(delta.x * .40, delta.y * .55, delta.z * .40);
            desired.add(offset);
            const range = isAnymal ? .066 : .041;
            desired.x = clamp(desired.x, ground.x - range, ground.x + range);
            desired.z = clamp(desired.z, ground.z - range, ground.z + range);
            desired.y = clamp(desired.y, ground.y - range, ground.y + range * .42);
        },
        step(blend) {
            if (desired.distanceToSquared(model.position) < .00000004) return false;
            previousPosition.copy(model.position);
            proposed.copy(previousPosition).lerp(desired, blend);
            const previous = Array.from(joints.values(), joint => [joint, joint.value]);
            model.position.copy(proposed);
            model.updateMatrixWorld(true);
            for (const { node, points, anchor, rest, chain } of feet) {
                solvePoint(node, anchor, chain, rest, 9);
                for (let pass = 0; pass < 3; pass++) {
                    const bottom = minHeight(node, points);
                    if (bottom >= 0) break;
                    target.copy(rest);
                    target.y += .001 - bottom;
                    solvePoint(node, anchor, chain, target, 6);
                }
            }
            if (!guard() || feet.some(foot => minHeight(foot.node, foot.points) < floorClearance)) {
                model.position.copy(previousPosition);
                for (const [joint, value] of previous) joint.set(value);
                model.updateMatrixWorld(true);
                desired.copy(previousPosition);
                return false;
            }
            return true;
        },
        reset() {
            model.position.copy(ground);
            desired.copy(ground);
        },
    };
}

// Retain surface vertices near each sole so floor checks use the actual foot
// contour, including when the link tilts during a weight shift.
function collectSole(node) {
    const points = [];
    const inverse = node.matrixWorld.clone().invert();
    const position = new Vector3();
    node.traverse(mesh => {
        if (!mesh.isMesh) return;
        const vertices = mesh.geometry.attributes.position;
        for (let i = 0; i < vertices.count; i++) {
            position.fromBufferAttribute(vertices, i).applyMatrix4(mesh.matrixWorld);
            if (position.y <= .15) points.push(position.clone().applyMatrix4(inverse));
        }
    });
    return points;
}

function minHeight(node, points) {
    const m = node.matrixWorld.elements;
    let bottom = Infinity;
    for (const { x, y, z } of points) bottom = Math.min(bottom, m[1] * x + m[5] * y + m[9] * z + m[13]);
    return bottom;
}

const pointWorld = new Vector3();
const error = new Vector3();
const lever = new Vector3();
const pivotWorld = new Vector3();
const worldRotation = new Quaternion();
const solveMatrix = new Matrix3();
const derivatives = Array.from({ length: 7 }, () => new Vector3());

// Damped least-squares IK keeps the point on a continuous path near
// singular poses and distributes the motion across the original joint axes.
function solvePoint(node, anchor, chain, target, iterations) {
    for (let iteration = 0; iteration < iterations; iteration++) {
        node.localToWorld(pointWorld.copy(anchor));
        error.copy(target).sub(pointWorld);
        if (error.lengthSq() < .00000016) return;
        let xx = .00085, yy = .00085, zz = .00085, xy = 0, xz = 0, yz = 0;
        for (let i = 0; i < chain.length; i++) {
            const { node: link, axis, pivot } = chain[i];
            link.localToWorld(pivotWorld.copy(pivot));
            link.getWorldQuaternion(worldRotation);
            lever.copy(pointWorld).sub(pivotWorld);
            const jacobian = derivatives[i].copy(axis).applyQuaternion(worldRotation).cross(lever);
            const { x, y, z } = jacobian;
            xx += x * x;
            yy += y * y;
            zz += z * z;
            xy += x * y;
            xz += x * z;
            yz += y * z;
        }
        solveMatrix.set(xx, xy, xz, xy, yy, yz, xz, yz, zz).invert();
        error.applyMatrix3(solveMatrix);
        for (let i = 0; i < chain.length; i++) {
            const joint = chain[i];
            joint.set(joint.value + clamp(derivatives[i].dot(error), -.075, .075));
        }
        node.updateWorldMatrix(true, false);
    }
}

function makeCollisionGuard(model, joints) {
    const ranges = new Map();
    const matrix = new Matrix4();
    model.traverse(mesh => {
        if (!mesh.isMesh) return;
        let link = mesh.parent;
        while (link !== model && !joints.has(link)) link = link.parent;
        if (!ranges.has(link)) ranges.set(link, new Box3());
        mesh.geometry.computeBoundingBox();
        matrix.copy(link.matrixWorld).invert().multiply(mesh.matrixWorld);
        ranges.get(link).union(mesh.geometry.boundingBox.clone().applyMatrix4(matrix));
    });
    const proxies = Array.from(ranges, ([link, bounds]) => {
        const local = new OBB();
        local.fromBox3(bounds);
        local.halfSize.multiplyScalar(.78);
        return { link, local, box: new OBB() };
    });
    const pairs = [];
    function update() {
        model.updateMatrixWorld(true);
        for (const { link, local, box } of proxies) {
            box.copy(local).applyMatrix4(link.matrixWorld);
            box.center.copy(local.center).applyMatrix4(link.matrixWorld);
        }
    }
    function adjacent(child, parent) {
        let node = child.parent;
        while (node && node !== model && !joints.has(node)) node = node.parent;
        return node === parent;
    }
    update();
    for (let i = 0; i < proxies.length; i++) {
        for (const b of proxies.slice(i + 1)) {
            const a = proxies[i];
            if (adjacent(a.link, b.link) || adjacent(b.link, a.link) || a.box.intersectsOBB(b.box)) continue;
            pairs.push([a.box, b.box]);
        }
    }
    return () => {
        update();
        return pairs.every(([a, b]) => !a.intersectsOBB(b));
    };
}
