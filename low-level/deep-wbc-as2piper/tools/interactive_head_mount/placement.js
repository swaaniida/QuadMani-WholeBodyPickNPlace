import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';

const modelUrl = new URL('/model/urdf/as2piper_center_umi_orin64.urdf', location.href);
const canvas = document.querySelector('#view');
const status = document.querySelector('#status');
const scene = new THREE.Scene();
const robot = new THREE.Group();
const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 20);
const links = new Map();
const meshes = new Map();
const jointFrames = new Map();
const targets = {
  piper: { joint: 'as2_assumed_interface_fixed', reference: 'piper_base_link', support: 'mount_plate' },
  orin: { joint: 'jetson_agx_orin64_fixed', reference: 'jetson_agx_orin64_link', support: 'jetson_agx_orin64_link' },
};
const pose = {
  ...Object.fromEntries(['FL', 'FR', 'RL', 'RR'].flatMap(leg => [
    [leg + '_hip_joint', leg.endsWith('L') ? -0.1 : 0.1],
    [leg + '_thigh_joint', 0.9],
    [leg + '_calf_joint', -1.8],
  ])),
  piper_joint1: 0,
  piper_joint2: 0,
  piper_joint3: 0,
  piper_joint4: 0,
  piper_joint5: 0,
  piper_joint6: 0,
  piper_gripper_joint1: 0.049,
  piper_gripper_joint2: -0.049,
};
let source;

function vector(text = '0 0 0') {
  return new THREE.Vector3(...text.trim().split(/\s+/).map(Number));
}

function setOrigin(object, element) {
  object.position.copy(vector(element?.getAttribute('xyz') ?? undefined));
  const rpy = vector(element?.getAttribute('rpy') ?? undefined);
  object.rotation.set(rpy.x, rpy.y, rpy.z, 'ZYX');
}

async function fetchAsset(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${url.pathname}`);
  return response;
}

async function loadStl(url) {
  const data = new DataView(await (await fetchAsset(url)).arrayBuffer());
  const triangles = data.getUint32(80, true);
  if (data.byteLength !== 84 + 50 * triangles) throw new Error('Binary STL 형식 오류: ' + url.pathname);
  const positions = new Float32Array(triangles * 9);
  for (let i = 0; i < triangles; i++) {
    for (let j = 0; j < 9; j++) {
      positions[i * 9 + j] = data.getFloat32(96 + i * 50 + j * 4, true);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  return geometry;
}

async function addVisual(link, visual, collision) {
  const name = link.name;
  let element = visual.querySelector('geometry > *');
  let filename = element?.getAttribute('filename');
  let origin = visual.querySelector('origin');
  if (filename && !/\.stl$/i.test(filename)) {
    element = collision?.querySelector('geometry > mesh');
    filename = element?.getAttribute('filename');
    origin = collision?.querySelector('origin');
  }
  let geometry;
  if (filename) {
    const url = new URL(filename, modelUrl);
    if (!meshes.has(url.href)) meshes.set(url.href, loadStl(url));
    geometry = await meshes.get(url.href);
  } else if (element?.localName === 'box') {
    geometry = new THREE.BoxGeometry(...vector(element.getAttribute('size')).toArray());
  } else {
    throw new Error('지원하지 않는 메시 형상: ' + name);
  }
  const color = name.startsWith('jetson') ? 0xe77536
    : name.startsWith('piper_gripper_link') ? (filename.includes('tpu') ? 0x323944 : 0xd69b52)
    : name.startsWith('piper') || name === 'mount_plate' ? 0x218b90
    : 0xa6b0bd;
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color, roughness: 0.75, side: THREE.DoubleSide }));
  setOrigin(mesh, origin);
  mesh.scale.copy(vector(element.getAttribute('scale') ?? '1 1 1'));
  link.add(mesh);
}

async function loadRobot() {
  source = await (await fetchAsset(modelUrl)).text();
  const doc = new DOMParser().parseFromString(source, 'application/xml');
  if (doc.documentElement.localName !== 'robot') throw new Error('URDF를 읽을 수 없습니다.');
  const tasks = [];
  for (const element of doc.querySelectorAll('robot > link')) {
    const link = new THREE.Group();
    link.name = element.getAttribute('name');
    links.set(link.name, link);
    for (const visual of element.querySelectorAll('visual')) {
      tasks.push(addVisual(link, visual, element.querySelector('collision')));
    }
  }
  robot.add(links.get('base_link'));
  for (const joint of doc.querySelectorAll('robot > joint')) {
    const name = joint.getAttribute('name');
    const parent = links.get(joint.querySelector('parent').getAttribute('link'));
    const child = links.get(joint.querySelector('child').getAttribute('link'));
    const frame = new THREE.Group();
    setOrigin(frame, joint.querySelector('origin'));
    parent.add(frame);
    frame.add(child);
    jointFrames.set(name, frame);
    if (joint.getAttribute('type') !== 'fixed') {
      const axis = vector(joint.querySelector('axis').getAttribute('xyz')).normalize();
      if (joint.getAttribute('type') === 'prismatic') child.position.copy(axis.multiplyScalar(pose[name]));
      else child.quaternion.setFromAxisAngle(axis, pose[name]);
    }
  }
  await Promise.all(tasks);
}

function localPoint(object) {
  return robot.worldToLocal(object.getWorldPosition(new THREE.Vector3()));
}

function moveTarget(target, point) {
  const reference = links.get(target.reference);
  const parent = target.frame.parent;
  const goal = parent.worldToLocal(robot.localToWorld(point.clone()));
  const current = parent.worldToLocal(reference.getWorldPosition(new THREE.Vector3()));
  target.frame.position.add(goal.sub(current));
}

function showPosition(target) {
  const point = localPoint(links.get(target.reference));
  for (const input of target.inputs) input.value = format(point[input.dataset.axis]);
}

function format(value) {
  return Number(value.toFixed(9)).toString();
}

function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setupControls() {
  for (const [name, target] of Object.entries(targets)) {
    target.frame = jointFrames.get(target.joint);
    target.initial = target.frame.position.clone();
    const fieldset = document.querySelector(`#${name}-fields`);
    target.inputs = fieldset.querySelectorAll('input[type=number]');
    showPosition(target);
    fieldset.disabled = false;
    for (const input of target.inputs) {
      input.addEventListener('input', () => {
        if (!Number.isFinite(input.valueAsNumber)) return;
        const point = localPoint(links.get(target.reference));
        point[input.dataset.axis] = input.valueAsNumber;
        moveTarget(target, point);
        fieldset.querySelector('input[type=radio]').checked = true;
        status.textContent = `${name === 'piper' ? 'PiPER + 장착판' : 'Orin'} 위치를 변경했습니다.`;
      });
      input.addEventListener('blur', () => showPosition(target));
    }
  }

  const ray = new THREE.Raycaster();
  let pointerDown;
  canvas.addEventListener('pointerdown', e => {
    if (e.button === 0 && e.isPrimary) pointerDown = [e.clientX, e.clientY];
  });
  canvas.addEventListener('pointercancel', () => { pointerDown = null; });
  canvas.addEventListener('pointerup', e => {
    if (!pointerDown || e.button !== 0 || !e.isPrimary) return;
    const distance = Math.hypot(e.clientX - pointerDown[0], e.clientY - pointerDown[1]);
    pointerDown = null;
    if (distance > 4) return;
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(
      2 * (e.clientX - rect.left) / rect.width - 1,
      1 - 2 * (e.clientY - rect.top) / rect.height,
    ), camera);
    const bodyMeshes = links.get('base_link').children.filter(child => child.isMesh);
    const hit = ray.intersectObjects(bodyMeshes, false).find(item =>
      item.face.normal.clone().transformDirection(item.object.matrixWorld).z > 0.28);
    if (!hit) {
      status.textContent = 'AS2 상판을 클릭하거나 XYZ를 입력하세요.';
      return;
    }
    const name = document.querySelector('input[name=target]:checked').value;
    const target = targets[name];
    const bounds = new THREE.Box3().setFromObject(
      links.get(target.support).children.find(child => child.isMesh),
    );
    const bottom = bounds.getCenter(new THREE.Vector3()).setZ(bounds.min.z);
    const offset = localPoint(links.get(target.reference)).sub(robot.worldToLocal(bottom));
    moveTarget(target, robot.worldToLocal(hit.point.clone()).add(offset));
    showPosition(target);
    status.textContent = `${name === 'piper' ? '장착판' : 'Orin'} 밑면 중심을 선택점에 맞췄습니다.`;
  });

  for (const id of ['reset', 'json', 'urdf']) document.querySelector('#' + id).disabled = false;
  document.querySelector('#reset').onclick = () => {
    for (const target of Object.values(targets)) {
      target.frame.position.copy(target.initial);
      showPosition(target);
    }
    status.textContent = '두 장치를 URDF 초기 위치로 돌렸습니다.';
  };
  document.querySelector('#json').onclick = () => {
    download('as2_piper_orin_placement.json', JSON.stringify({
      coordinate_frame: 'AS2 base_link',
      piper_base_link_origin_xyz_m: localPoint(links.get(targets.piper.reference)).toArray().map(v => Number(format(v))),
      orin_box_center_xyz_m: localPoint(links.get(targets.orin.reference)).toArray().map(v => Number(format(v))),
    }, null, 2) + '\n', 'application/json');
    status.textContent = '두 장치의 XYZ를 저장했습니다.';
  };
  document.querySelector('#urdf').onclick = () => {
    const doc = new DOMParser().parseFromString(source, 'application/xml');
    for (const target of Object.values(targets)) {
      doc.querySelector(`joint[name="${target.joint}"] > origin`).setAttribute(
        'xyz', target.frame.position.toArray().map(format).join(' '),
      );
    }
    download('as2piper_center_umi_orin64_placement.urdf',
      new XMLSerializer().serializeToString(doc), 'application/xml');
    status.textContent = 'URDF를 저장했습니다. 원본과 같은 urdf 폴더에 넣으세요.';
  };
}

async function main() {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  camera.up.set(0, 0, 1);
  camera.position.set(0.85, -1.4, 0.95);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.target.set(0, 0, 0.37);
  controls.update();
  scene.background = new THREE.Color('#e8edf2');
  scene.add(robot, new THREE.HemisphereLight(0xffffff, 0x738191, 2.1));
  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(0.4, -1.2, 2.4);
  scene.add(key);
  const grid = new THREE.GridHelper(2, 40, 0x8593a0, 0xc6d1dc);
  grid.rotation.x = Math.PI / 2;
  scene.add(grid);
  await loadRobot();
  const footBottoms = ['FL', 'FR', 'RL', 'RR'].map(leg =>
    new THREE.Box3().setFromObject(links.get(leg + '_foot')).min.z);
  robot.position.z = -Math.min(...footBottoms);
  setupControls();
  const resize = () => {
    const { clientWidth: width, clientHeight: height } = canvas;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(canvas);
  resize();
  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
  status.textContent = '중앙 장착 모델을 불러왔습니다.';
}

main().catch(error => {
  console.error(error);
  status.textContent = '미리보기 오류: ' + error.message;
});
