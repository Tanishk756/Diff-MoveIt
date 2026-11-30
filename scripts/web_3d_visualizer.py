#!/usr/bin/env python3
"""
Diff-MoveIt Detailed 3D WebGL Workcell Visualizer & Telemetry Server (Port 8090).
Renders the exact Franka Emika Panda DAE meshes in a detailed industrial workcell:
- Steel pedestal, 4-legged workbench, hazard rails, overhead gantry & camera pod
- 4-walled Blue Sorting Tray + Pickable Orange Workpiece (grasped & carried live!)
- Precision Green Assembly Socket + Spare Parts Rack + Safety Perimeter Floor
- Moving Red Dynamic Obstacle + Safety Halo + Live TCP Trail + 5-Step Task Stepper
"""

import json
import math
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from diff_moveit_msgs.msg import BarrierTelemetry, DynamicObstacleState, TrajectoryChunk
from diff_moveit_msgs.srv import ToggleSafetyFilter, ResetEnvironment

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Diff-MoveIt Live 3D Workcell (MuJoCo / Gazebo)</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { background: #090d16; color: #f1f5f9; overflow: hidden; display: flex; flex-direction: column; height: 100vh; }
  header {
    height: 54px; background: #111827; border-bottom: 1px solid #1e293b;
    display: flex; align-items: center; justify-content: space-between; padding: 0 20px;
  }
  .brand { font-weight: 700; font-size: 17px; color: #38bdf8; letter-spacing: 0.5px; }
  .brand span { color: #cbd5e1; font-weight: 400; font-size: 13px; margin-left: 10px; }
  .controls { display: flex; gap: 10px; align-items: center; }
  .pill { padding: 4px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #064e3b; color: #34d399; border: 1px solid #059669; }
  .pill.warn { background: #451a03; color: #fbbf24; border-color: #d97706; }
  button {
    padding: 6px 14px; border-radius: 6px; border: 1px solid #334155; background: #1e293b;
    color: #f8fafc; cursor: pointer; font-size: 12px; font-weight: 600;
  }
  button:hover { background: #334155; }
  main { flex: 1; display: flex; position: relative; }
  #viewport { flex: 1; position: relative; }
  #phase-hud {
    position: absolute; top: 14px; left: 16px; z-index: 10;
    background: rgba(15, 23, 42, 0.90); border: 1px solid #38bdf8; border-radius: 8px;
    padding: 10px 14px; pointer-events: none; backdrop-filter: blur(6px); min-width: 340px;
  }
  #phase-hud .phase-title { font-size: 14px; font-weight: 700; color: #38bdf8; }
  #phase-hud .phase-sub { font-size: 12px; color: #cbd5e1; margin-top: 3px; font-family: monospace; }
  #stepper {
    position: absolute; bottom: 16px; left: 16px; right: 16px; z-index: 10;
    display: flex; gap: 8px; pointer-events: none;
  }
  .step-box {
    flex: 1; background: rgba(15, 23, 42, 0.85); border: 1px solid #334155; border-radius: 6px;
    padding: 7px 10px; font-size: 11px; color: #94a3b8; text-align: center; font-weight: 600;
  }
  .step-box.active { border-color: #38bdf8; color: #f8fafc; background: rgba(14, 116, 144, 0.45); }
  .step-box.done { border-color: #10b981; color: #6ee7b7; }
  #sidebar {
    width: 340px; background: #0f172a; border-left: 1px solid #1e293b;
    padding: 16px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto;
  }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; }
  .card h3 { font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: #38bdf8; margin-bottom: 8px; }
  .metric { display: flex; justify-content: space-between; font-size: 13px; margin: 5px 0; }
  .val { font-family: 'Consolas', monospace; font-weight: 700; color: #f8fafc; }
  .bar-bg { height: 10px; background: #0f172a; border-radius: 5px; overflow: hidden; margin-top: 6px; }
  .bar-fill { height: 100%; width: 50%; background: #10b981; transition: width 0.08s, background 0.15s; }
  .joints { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 12px; font-family: monospace; }
  .legend { font-size: 11.5px; color: #cbd5e1; line-height: 1.55; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/ColladaLoader.js"></script>
</head>
<body>
<header>
  <div class="brand">DIFF-MOVEIT <span>Industrial Robotic Pick-and-Insert Workcell (7-DOF + 500 Hz QP-CBF)</span></div>
  <div class="controls">
    <div id="cbf-pill" class="pill">CBF SHIELD: ON</div>
    <button onclick="toggleCBF()">Toggle CBF</button>
    <button onclick="resetSim()">Reset Arm</button>
  </div>
</header>
<main>
  <div id="viewport">
    <div id="phase-hud">
      <div id="phase-title" class="phase-title">PHASE 1/5: Approach Blue Sorting Bin</div>
      <div id="phase-sub" class="phase-sub">Target: (0.46, -0.34, 0.22) | Dist: -- m | Gripper: OPEN</div>
    </div>
    <div id="stepper">
      <div id="st-1" class="step-box active">1. Approach Tray</div>
      <div id="st-2" class="step-box">2. Grasp Orange Peg</div>
      <div id="st-3" class="step-box">3. Carry & Dodge Obstacle</div>
      <div id="st-4" class="step-box">4. Insert Green Socket</div>
      <div id="st-5" class="step-box">5. Return Home</div>
    </div>
  </div>
  <aside id="sidebar">
    <div class="card">
      <h3>Task & Scene Legend</h3>
      <div class="legend">
        <div><span class="dot" style="background:#f97316"></span><b>Orange Peg:</b> Workpiece picked from Blue Tray</div>
        <div><span class="dot" style="background:#16a34a"></span><b>Green Socket:</b> Precision assembly target</div>
        <div><span class="dot" style="background:#ef4444"></span><b>Red Sphere:</b> Moving obstacle + safety halo</div>
        <div><span class="dot" style="background:#38bdf8"></span><b>Blue Line:</b> Nominal diffusion trajectory</div>
        <div><span class="dot" style="background:#10b981"></span><b>Green Trail:</b> Executed safe path</div>
      </div>
    </div>
    <div class="card">
      <h3>Control Barrier Margin h(q)</h3>
      <div class="metric"><span>h(q) Signed Margin</span><span id="m-hq" class="val">-- m</span></div>
      <div class="metric"><span>Critical Link</span><span id="m-link" class="val">--</span></div>
      <div class="bar-bg"><div id="hq-bar" class="bar-fill"></div></div>
    </div>
    <div class="card">
      <h3>500 Hz QP-CBF Solver</h3>
      <div class="metric"><span>QP Solve Time</span><span id="m-qp" class="val">-- ms</span></div>
      <div class="metric"><span>Safety Perturbation ||du||</span><span id="m-du" class="val">-- rad/s</span></div>
      <div class="metric"><span>QP Status</span><span id="m-opt" class="val">--</span></div>
    </div>
    <div class="card">
      <h3>Coordinates</h3>
      <div class="metric"><span>Obstacle (World)</span><span id="m-obs" class="val">--</span></div>
      <div class="metric"><span>Gripper TCP (link0)</span><span id="m-tcp" class="val">--</span></div>
    </div>
    <div class="card">
      <h3>Franka 7-DOF Joint Angles (rad)</h3>
      <div id="joints-grid" class="joints"></div>
    </div>
  </aside>
</main>
<script>
const vp = document.getElementById('viewport');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1120);
scene.fog = new THREE.Fog(0x0b1120, 4.0, 11.0);

const camera = new THREE.PerspectiveCamera(46, vp.clientWidth / vp.clientHeight, 0.05, 30);
camera.up.set(0, 0, 1);
camera.position.set(1.55, -1.35, 1.22);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(vp.clientWidth, vp.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
vp.appendChild(renderer.domElement);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.target.set(0.38, -0.04, 0.56);
controls.update();

// Studio Lighting
scene.add(new THREE.HemisphereLight(0xe2e8f0, 0x1e293b, 0.75));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.95);
dirLight.position.set(2.2, -1.8, 3.8);
dirLight.castShadow = true;
scene.add(dirLight);
const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.35);
rimLight.position.set(-1.5, 2.0, 2.0);
scene.add(rimLight);

// Industrial Workshop Floor + Safety Perimeter Ring
const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(12, 12),
  new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.85 })
);
scene.add(floor);
const grid = new THREE.GridHelper(6, 24, 0x334155, 0x1e293b);
grid.rotation.x = Math.PI / 2;
grid.position.z = 0.001;
scene.add(grid);

const safetyRing = new THREE.Mesh(
  new THREE.RingGeometry(1.12, 1.16, 64),
  new THREE.MeshBasicMaterial({ color: 0xeab308, side: THREE.DoubleSide })
);
safetyRing.position.set(0.30, 0, 0.002);
scene.add(safetyRing);

// Robot Steel Pedestal + Mounting Flange
const steelMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.5, roughness: 0.4 });
const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.16, 0.38, 32), steelMat);
ped.rotation.x = Math.PI / 2; ped.position.set(0, 0, 0.19);
scene.add(ped);
const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 0.02, 32), new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.6 }));
flange.rotation.x = Math.PI / 2; flange.position.set(0, 0, 0.39);
scene.add(flange);

// Detailed Workbench (Top + 4 Steel Legs + Alignment Mat + Hazard Guard Rail)
// Spans x = 0.20..0.96 m so there is a clean 4 cm gap from the pedestal (r = 0.16 m)
const tableGroup = new THREE.Group();
const tableTop = new THREE.Mesh(
  new THREE.BoxGeometry(0.76, 1.34, 0.05),
  new THREE.MeshStandardMaterial({ color: 0x263142, roughness: 0.5, metalness: 0.2 })
);
tableTop.position.set(0.58, 0, 0.375);
tableGroup.add(tableTop);

// Workspace Alignment Mat
const mat = new THREE.Mesh(
  new THREE.BoxGeometry(0.64, 1.12, 0.004),
  new THREE.MeshStandardMaterial({ color: 0x1a2232, roughness: 0.8 })
);
mat.position.set(0.56, 0, 0.402);
tableGroup.add(mat);

// 4 Table Legs
for (const lx of [0.24, 0.92]) {
  for (const ly of [-0.60, 0.60]) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, 0.35), steelMat);
    leg.position.set(lx, ly, 0.175);
    tableGroup.add(leg);
  }
}

// Back Hazard Guard Rail + Overhead Gantry
const yellowMat = new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.4 });
const rail = new THREE.Mesh(new THREE.BoxGeometry(0.03, 1.34, 0.08), yellowMat);
rail.position.set(0.945, 0, 0.44);
tableGroup.add(rail);

const gantryMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.7, roughness: 0.3 });
for (const gy of [-0.62, 0.62]) {
  const post = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.04, 0.82), gantryMat);
  post.position.set(0.90, gy, 0.81);
  tableGroup.add(post);
}
const beam = new THREE.Mesh(new THREE.BoxGeometry(0.04, 1.28, 0.04), gantryMat);
beam.position.set(0.90, 0, 1.22);
tableGroup.add(beam);
const camPod = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.12, 0.05), new THREE.MeshStandardMaterial({ color: 0x0f172a }));
camPod.position.set(0.86, 0, 1.20);
tableGroup.add(camPod);
scene.add(tableGroup);

// Hollow 4-Walled Blue Sorting Tray (Pick Zone at [0.46, -0.34, 0.40])
const trayGroup = new THREE.Group();
trayGroup.position.set(0.46, -0.34, 0.405);
const blueMat = new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.4 });
const trayBase = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.24, 0.015), blueMat);
trayBase.position.z = 0.0075;
trayGroup.add(trayBase);
const wallSpecs = [
  [0, -0.112, 0.22, 0.016], [0, 0.112, 0.22, 0.016],
  [-0.102, 0, 0.016, 0.24], [0.102, 0, 0.016, 0.24]
];
for (const [wx, wy, sx, sy] of wallSpecs) {
  const w = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, 0.055), blueMat);
  w.position.set(wx, wy, 0.032);
  trayGroup.add(w);
}
scene.add(trayGroup);

// Precision Green Assembly Socket (Place Zone at [0.55, 0.12, 0.40])
const sockGroup = new THREE.Group();
sockGroup.position.set(0.55, 0.12, 0.405);
const sockBase = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.16, 0.035), new THREE.MeshStandardMaterial({ color: 0x15803d, roughness: 0.4 }));
sockBase.position.z = 0.0175;
sockGroup.add(sockBase);
const sockHole = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.036, 0.038, 24), new THREE.MeshStandardMaterial({ color: 0x052e16 }));
sockHole.rotation.x = Math.PI / 2; sockHole.position.z = 0.02;
sockGroup.add(sockHole);
const sockRing = new THREE.Mesh(new THREE.TorusGeometry(0.045, 0.005, 12, 32), new THREE.MeshBasicMaterial({ color: 0x4ade80 }));
sockRing.position.z = 0.038;
sockGroup.add(sockRing);
scene.add(sockGroup);

// Spare Parts Rack on right side
const rack = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.18, 0.03), steelMat);
rack.position.set(0.55, 0.42, 0.42);
scene.add(rack);
for (const ry of [0.37, 0.47]) {
  const spare = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.06, 16), new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.5 }));
  spare.rotation.x = Math.PI / 2; spare.position.set(0.55, ry, 0.465);
  scene.add(spare);
}

// Pickable Orange Workpiece Peg (Moves from Blue Tray -> Gripper -> Green Socket!)
const pegMesh = new THREE.Mesh(
  new THREE.CylinderGeometry(0.025, 0.025, 0.075, 24),
  new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.35 })
);
pegMesh.rotation.x = Math.PI / 2;
pegMesh.position.set(0.46, -0.34, 0.455);
scene.add(pegMesh);

// Floating 3D Text Sprite Helper
function makeLabel(text, color) {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 96;
  const ctx = c.getContext('2d');
  ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
  ctx.strokeStyle = color; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.roundRect(8, 8, 496, 80, 14); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 30px Segoe UI, sans-serif';
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(text, 256, 48);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true }));
  sp.scale.set(0.32, 0.06, 1);
  return sp;
}
const lblPick = makeLabel('PICK: Blue Tray', '#3b82f6'); lblPick.position.set(0.46, -0.34, 0.56); scene.add(lblPick);
const lblPlace = makeLabel('PLACE: Green Socket', '#22c55e'); lblPlace.position.set(0.55, 0.12, 0.56); scene.add(lblPlace);
const lblObs = makeLabel('MOVING OBSTACLE', '#ef4444'); scene.add(lblObs);

// Dynamic Obstacle + Safety Halo
const obsMesh = new THREE.Mesh(new THREE.SphereGeometry(0.07, 24, 24), new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.3 }));
const haloMesh = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 24), new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true, transparent: true, opacity: 0.30 }));
scene.add(obsMesh);
scene.add(haloMesh);

// Franka Panda Articulated Kinematic Chain with EXACT URDF DAE Meshes
const baseGroup = new THREE.Group();
baseGroup.position.set(0, 0, 0.4);
scene.add(baseGroup);

const loader = new THREE.ColladaLoader();
function loadDae(name, parentGroup, pos, rot, cb) {
  loader.load('/meshes/' + name, (collada) => {
    const model = collada.scene;
    model.rotation.set(0, 0, 0);
    if (pos) model.position.set(...pos);
    if (rot) model.rotation.set(...rot);
    parentGroup.add(model);
    if (cb) cb(model);
  });
}

loadDae('link0.dae', baseGroup);

const jGroups = [];
let parent = baseGroup;
const specs = [
  { pos: [0,0,0.333],       rx: 0,           mesh: 'link1.dae' },
  { pos: [0,0,0],           rx: -Math.PI/2,  mesh: 'link2.dae' },
  { pos: [0,-0.316,0],      rx: Math.PI/2,   mesh: 'link3.dae' },
  { pos: [0.0825,0,0],      rx: Math.PI/2,   mesh: 'link4.dae' },
  { pos: [-0.0825,0.384,0], rx: -Math.PI/2,  mesh: 'link5.dae' },
  { pos: [0,0,0],           rx: Math.PI/2,   mesh: 'link6.dae' },
  { pos: [0.088,0,0],       rx: Math.PI/2,   mesh: 'link7.dae' },
];
for (const s of specs) {
  const pre = new THREE.Group();
  pre.position.set(...s.pos); pre.rotation.x = s.rx;
  parent.add(pre);
  const rotZ = new THREE.Group();
  pre.add(rotZ);
  loadDae(s.mesh, rotZ);
  jGroups.push(rotZ);
  parent = rotZ;
}

const hand = new THREE.Group();
hand.position.set(0, 0, 0.107);
hand.rotation.z = -Math.PI / 4;
parent.add(hand);
loadDae('hand.dae', hand);
let fingerL = null, fingerR = null;
loadDae('finger.dae', hand, [0, 0.032, 0.0584], [0, 0, 0], (m) => { fingerL = m; });
loadDae('finger.dae', hand, [0, -0.032, 0.0584], [0, 0, Math.PI], (m) => { fingerR = m; });

// Blue Nominal Trajectory Ribbon + Green Executed TCP Trail
const trajGeom = new THREE.BufferGeometry();
const trajLine = new THREE.Line(trajGeom, new THREE.LineBasicMaterial({ color: 0x38bdf8 }));
scene.add(trajLine);

const trailPts = [];
const trailGeom = new THREE.BufferGeometry();
const trailLine = new THREE.Line(trailGeom, new THREE.LineBasicMaterial({ color: 0x10b981 }));
scene.add(trailLine);

// Glowing Target Waypoint Ring
const targetGroup = new THREE.Group();
const targetRing = new THREE.Mesh(new THREE.TorusGeometry(0.052, 0.007, 12, 32), new THREE.MeshBasicMaterial({ color: 0x22d3ee }));
const targetSphere = new THREE.Mesh(new THREE.SphereGeometry(0.018, 16, 16), new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.85 }));
targetGroup.add(targetRing); targetGroup.add(targetSphere);
scene.add(targetGroup);

let cbfEnabled = true;
async function toggleCBF() {
  cbfEnabled = !cbfEnabled;
  await fetch('/api/toggle_cbf?enable=' + (cbfEnabled ? '1' : '0'));
}
async function resetSim() {
  trailPts.length = 0;
  await fetch('/api/reset');
}

async function pollState() {
  try {
    const r = await fetch('/api/state');
    const s = await r.json();
    for (let i = 0; i < 7; i++) jGroups[i].rotation.z = s.q[i];
    obsMesh.position.set(s.obs[0], s.obs[1], s.obs[2]);
    haloMesh.position.set(s.obs[0], s.obs[1], s.obs[2]);
    lblObs.position.set(s.obs[0], s.obs[1], s.obs[2] + 0.16);

    // Update Workpiece Peg from real MuJoCo rigid-body pose if available, else phase fallback
    const carrying = (s.phase === 3 || s.phase === 4);
    const placed = (s.phase === 5);
    if (fingerL && fingerR) {
      const fOff = (carrying || s.phase === 2) ? 0.018 : 0.036;
      fingerL.position.y = fOff;
      fingerR.position.y = -fOff;
    }
    if (s.peg_pose && s.peg_pose.length === 3 && s.has_peg_pose) {
      pegMesh.position.set(s.peg_pose[0], s.peg_pose[1], s.peg_pose[2]);
    } else if (carrying) {
      pegMesh.position.set(s.tcp[0], s.tcp[1], s.tcp[2] + 0.4 - 0.01);
    } else if (placed) {
      pegMesh.position.set(0.55, 0.12, 0.465);
    } else {
      pegMesh.position.set(0.46, -0.34, 0.455);
    }

    // Update TCP trail
    const tcpWorld = new THREE.Vector3(s.tcp[0], s.tcp[1], s.tcp[2] + 0.4);
    if (trailPts.length === 0 || trailPts[trailPts.length - 1].distanceTo(tcpWorld) > 0.01) {
      trailPts.push(tcpWorld);
      if (trailPts.length > 90) trailPts.shift();
      trailGeom.setFromPoints(trailPts);
    }

    document.getElementById('m-hq').textContent = s.h_q.toFixed(4) + ' m';
    document.getElementById('m-link').textContent = s.critical_link;
    document.getElementById('m-qp').textContent = s.solve_ms.toFixed(3) + ' ms';
    document.getElementById('m-du').textContent = s.du.toFixed(3) + ' rad/s';
    document.getElementById('m-opt').textContent = s.qp_optimal ? 'OPTIMAL' : 'RELAXED';
    document.getElementById('m-obs').textContent = s.obs.map(v => v.toFixed(2)).join(', ');
    document.getElementById('m-tcp').textContent = s.tcp.map(v => v.toFixed(2)).join(', ');

    const pct = Math.max(0, Math.min(100, (s.h_q / 0.20) * 100));
    const bar = document.getElementById('hq-bar');
    bar.style.width = pct + '%';
    bar.style.background = s.h_q > 0.05 ? '#10b981' : (s.h_q > 0 ? '#f59e0b' : '#ef4444');

    const pill = document.getElementById('cbf-pill');
    pill.textContent = s.du > 0.05 ? 'CBF INTERVENING' : 'CBF SHIELD: ACTIVE';
    pill.className = s.du > 0.05 ? 'pill warn' : 'pill';

    document.getElementById('joints-grid').innerHTML = s.q.map((v, i) => `<div>q${i+1}: ${v.toFixed(3)}</div>`).join('');

    if (s.traj && s.traj.length > 1) {
      trajGeom.setFromPoints(s.traj.map(p => new THREE.Vector3(p[0], p[1], p[2] + 0.4)));
    }
    if (s.goal && s.goal.length === 3) {
      targetGroup.position.set(s.goal[0], s.goal[1], s.goal[2] + 0.4);
      const dx = s.goal[0] - s.tcp[0], dy = s.goal[1] - s.tcp[1], dz = s.goal[2] - s.tcp[2];
      const dist = Math.sqrt(dx*dx + dy*dy + dz*dz);
      const gripTxt = carrying ? 'HOLDING PEG' : 'OPEN';
      document.getElementById('phase-title').textContent = `PHASE ${s.phase}/${s.total}: ${s.label}`;
      document.getElementById('phase-sub').textContent = `Target: (${s.goal.map(v => v.toFixed(2)).join(', ')}) | Dist: ${dist.toFixed(3)} m | Gripper: ${gripTxt}`;
      for (let i = 1; i <= 5; i++) {
        const el = document.getElementById('st-' + i);
        el.className = 'step-box' + (i === s.phase ? ' active' : (i < s.phase ? ' done' : ''));
      }
    }
  } catch (e) {}
}
setInterval(pollState, 33);

window.addEventListener('resize', () => {
  camera.aspect = vp.clientWidth / vp.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(vp.clientWidth, vp.clientHeight);
});

function animate() {
  requestAnimationFrame(animate);
  const pulse = 1.0 + 0.15 * Math.sin(performance.now() * 0.006);
  targetRing.scale.set(pulse, pulse, 1);
  controls.update();
  renderer.render(scene, camera);
}
animate();
</script>
</body>
</html>
"""


def panda_tcp(q):
    pi2, pi4 = math.pi / 2.0, math.pi / 4.0
    def rz(t):
        c, s = math.cos(t), math.sin(t)
        return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    def rx(a):
        c, s = math.cos(a), math.sin(a)
        return [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]
    def tr(x, y, z):
        return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]
    def mul(A, B):
        return [[sum(A[i][k]*B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    T = tr(0, 0, 0.333)
    T = mul(T, rz(q[0]))
    T = mul(T, mul(rx(-pi2), rz(q[1])))
    T = mul(T, mul(tr(0, -0.316, 0), mul(rx(pi2), rz(q[2]))))
    T = mul(T, mul(tr(0.0825, 0, 0), mul(rx(pi2), rz(q[3]))))
    T = mul(T, mul(tr(-0.0825, 0.384, 0), mul(rx(-pi2), rz(q[4]))))
    T = mul(T, mul(rx(pi2), rz(q[5])))
    T = mul(T, mul(tr(0.088, 0, 0), mul(rx(pi2), rz(q[6]))))
    T = mul(T, mul(tr(0, 0, 0.107), mul(rz(-pi4), tr(0, 0, 0.1034))))
    return [T[0][3], T[1][3], T[2][3]]


class WebVizBridge(Node):
    def __init__(self):
        super().__init__('web_3d_visualizer')
        self.lock = threading.Lock()
        self.state = {
            "q": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
            "obs": [0.42, 0.0, 0.72],
            "tcp": [0.307, 0.0, 0.487],
            "h_q": 0.15,
            "critical_link": "panda_tcp",
            "solve_ms": 0.05,
            "du": 0.0,
            "qp_optimal": True,
            "traj": [],
            "phase": 1,
            "total": 5,
            "label": "Approach Blue Sorting Bin",
            "goal": [0.46, -0.34, 0.22],
            "peg_pose": [0.46, -0.34, 0.455],
            "has_peg_pose": False,
        }

        self.create_subscription(JointState, '/joint_states', self.on_js, 10)
        self.create_subscription(PoseStamped, '/diff_moveit/peg_pose', self.on_peg, 10)
        self.create_subscription(DynamicObstacleState, '/diff_moveit/dynamic_obstacle', self.on_obs, 10)
        self.create_subscription(BarrierTelemetry, '/diff_moveit/barrier_telemetry', self.on_tel, 10)
        self.create_subscription(TrajectoryChunk, '/diff_moveit/trajectory_chunk', self.on_chunk, 10)
        self.create_subscription(String, '/diff_moveit/task_status', self.on_status, 10)

        self.toggle_cli = self.create_client(ToggleSafetyFilter, '/diff_moveit/toggle_safety_filter')
        self.reset_cli = self.create_client(ResetEnvironment, '/diff_moveit/reset_environment')

    def on_js(self, msg: JointState):
        if len(msg.position) >= 7:
            q = list(msg.position[:7])
            tcp = panda_tcp(q)
            with self.lock:
                self.state["q"] = q
                self.state["tcp"] = tcp

    def on_peg(self, msg: PoseStamped):
        with self.lock:
            self.state["peg_pose"] = [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
            self.state["has_peg_pose"] = True

    def on_obs(self, msg: DynamicObstacleState):
        with self.lock:
            self.state["obs"] = [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]

    def on_tel(self, msg: BarrierTelemetry):
        with self.lock:
            self.state["h_q"] = float(msg.barrier_value)
            self.state["critical_link"] = msg.critical_link_name or "panda_tcp"
            self.state["solve_ms"] = float(msg.solve_time_ms)
            self.state["du"] = float(msg.velocity_perturbation_norm)
            self.state["qp_optimal"] = bool(msg.qp_optimal)

    def on_chunk(self, msg: TrajectoryChunk):
        pts = [panda_tcp(wp.positions) for wp in msg.waypoints[::2] if len(wp.positions) >= 7]
        with self.lock:
            self.state["traj"] = pts

    def on_status(self, msg: String):
        try:
            d = json.loads(msg.data)
            with self.lock:
                self.state["phase"] = d.get("phase", 1)
                self.state["total"] = d.get("total", 5)
                self.state["label"] = d.get("label", "")
                self.state["goal"] = d.get("goal", [0.46, -0.34, 0.22])
        except Exception:
            pass


def make_handler(bridge: WebVizBridge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == '/' or self.path.startswith('/index'):
                body = HTML_PAGE.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == '/api/state':
                with bridge.lock:
                    body = json.dumps(bridge.state).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith('/api/toggle_cbf'):
                enable = 'enable=1' in self.path
                if bridge.toggle_cli.service_is_ready():
                    req = ToggleSafetyFilter.Request()
                    req.enable_barrier_filter = enable
                    bridge.toggle_cli.call_async(req)
                self.send_response(200); self.end_headers(); self.wfile.write(b'ok')
            elif self.path == '/api/reset':
                if bridge.reset_cli.service_is_ready():
                    req = ResetEnvironment.Request()
                    req.experiment_scenario = "web_reset"
                    bridge.reset_cli.call_async(req)
                self.send_response(200); self.end_headers(); self.wfile.write(b'ok')
            elif self.path.startswith('/meshes/'):
                fname = os.path.basename(self.path)
                mesh_path = os.path.join('/opt/ros/humble/share/franka_description/meshes/robot_arms/fer/visual', fname)
                if os.path.isfile(mesh_path):
                    with open(mesh_path, 'rb') as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/xml')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404); self.end_headers()
            else:
                self.send_response(404); self.end_headers()
    return Handler


def main():
    rclpy.init()
    bridge = WebVizBridge()
    server = ThreadingHTTPServer(('0.0.0.0', 8090), make_handler(bridge))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    bridge.get_logger().info("Live 3D WebGL Visualizer serving at http://localhost:8090")
    try:
        rclpy.spin(bridge)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        bridge.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
