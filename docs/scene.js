import * as THREE from './three.module.min.js'

const COLUMN = 1.3 // distance between slots
const REACH = 0.82 // how far a slot runs from the middle
const SLOTS = {
  low: [-COLUMN, -REACH], high: [0, -REACH], max: [COLUMN, -REACH],
  medium: [-COLUMN, REACH], xhigh: [0, REACH], haiku: [COLUMN, REACH],
  neutral: [0, 0],
}
const LABELS = { haiku: 'ask Haiku' }
const RED = '#ff3b22'

function plateShape(w, h, r) {
  const s = new THREE.Shape()
  s.moveTo(-w + r, -h).lineTo(w - r, -h).absarc(w - r, -h + r, r, -Math.PI / 2, 0)
  s.lineTo(w, h - r).absarc(w - r, h - r, r, 0, Math.PI / 2)
  s.lineTo(-w + r, h).absarc(-w + r, h - r, r, Math.PI / 2, Math.PI)
  s.lineTo(-w, -h + r).absarc(-w + r, -h + r, r, Math.PI, Math.PI * 1.5)
  return s
}

function slotPath(w) {
  const X = COLUMN, Z = REACH, p = new THREE.Path()
  p.moveTo(-X - w, -Z)
  for (const x of [-X, 0, X]) {
    if (x > -X) p.lineTo(x - w, -w).lineTo(x - w, -Z)
    p.absarc(x, -Z, w, Math.PI, Math.PI * 2)
    if (x < X) p.lineTo(x + w, -w)
  }
  for (const x of [X, 0, -X]) {
    if (x < X) p.lineTo(x + w, w)
    p.lineTo(x + w, Z).absarc(x, Z, w, 0, Math.PI)
    if (x > -X) p.lineTo(x - w, w)
  }
  return p
}

// A dark room with a few soft lamps, so the metal and the knob have something to reflect.
function studio(renderer) {
  const room = new THREE.Scene()
  const lamp = (x, y, z, w, h, power) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color().setScalar(power), side: THREE.DoubleSide }))
    m.position.set(x, y, z)
    m.lookAt(0, 0, 0)
    room.add(m)
  }
  lamp(-4, 7, -3, 5, 3, 9)
  lamp(7, 5, -1, 3, 7, 8)
  lamp(3, 7, -5, 4, 2, 5)
  lamp(-7, 2, 3, 1, 6, 4)
  lamp(0, 5, 8, 6, 0.8, 3)
  const pmrem = new THREE.PMREMGenerator(renderer)
  const texture = pmrem.fromScene(room, 0.03).texture
  pmrem.dispose()
  return texture
}

function face() {
  const g = new THREE.Group()
  const white = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.25 })
  const black = new THREE.MeshStandardMaterial({ color: '#050505', roughness: 0.3 })
  const part = (geometry, material, x, y, z) => {
    const m = new THREE.Mesh(geometry, material)
    m.position.set(x, y, z)
    g.add(m)
    return m
  }
  const eyes = [-1, 1].map(side => {
    const eye = part(new THREE.SphereGeometry(0.15, 32, 24), white, side * 0.17, 0.08, 0.41)
    eye.scale.set(0.9, 1.1, 0.5)
    const pupil = part(new THREE.SphereGeometry(0.07, 24, 16), black, side * 0.17, 0.08, 0.475)
    pupil.scale.z = 0.4
    const brow = part(new THREE.CapsuleGeometry(0.022, 0.15, 6, 12), black, side * 0.18, 0.3, 0.41)
    return { side, eye, pupil, brow }
  })
  const mouth = part(new THREE.BufferGeometry(), black, 0, -0.2, 0.47)

  // bend: smile above zero, frown below. tilt: brows worried above zero, focused below. open: how wide the eyes are.
  const moods = {
    neutral: [0.03, 0, 1], low: [0.07, 0.1, 0.75], medium: [0.04, 0, 1], high: [0, -0.2, 1],
    xhigh: [-0.04, -0.4, 0.85], max: [-0.06, -0.55, 1.2], haiku: [-0.03, 0.45, 1.15],
  }
  return {
    group: g,
    mood(gear) {
      const [bend, tilt, open] = moods[gear]
      const curve = new THREE.QuadraticBezierCurve3(new THREE.Vector3(-0.11, bend / 2, -0.02), new THREE.Vector3(0, -bend * 1.5, 0.02), new THREE.Vector3(0.11, bend / 2, -0.02))
      mouth.geometry.dispose()
      mouth.geometry = new THREE.TubeGeometry(curve, 16, 0.018, 10)
      for (const { side, eye, brow } of eyes) {
        eye.scale.y = 1.1 * open
        brow.rotation.z = Math.PI / 2 - side * tilt
        brow.position.y = 0.2 + 0.1 * open
      }
    },
    look(x, y) {
      for (const { side, pupil } of eyes) pupil.position.set(side * 0.17 + x * 0.045, 0.08 + y * 0.05, 0.475)
    },
  }
}

export async function createScene(canvas, { still }) {
  await document.fonts.load('700 64px Archivo')
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true })
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFSoftShadowMap

  const scene = new THREE.Scene()
  scene.environment = studio(renderer)
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 50)
  const sun = new THREE.DirectionalLight('#ffffff', 2.5)
  sun.position.set(-3, 7, -1.5)
  sun.castShadow = true
  sun.shadow.mapSize.set(1024, 1024)
  sun.shadow.radius = 6
  Object.assign(sun.shadow.camera, { left: -3.5, right: 3.5, top: 3.5, bottom: -3.5 })
  scene.add(sun)

  const rig = new THREE.Group()
  scene.add(rig)
  const add = (geometry, material, x, y, z) => {
    const m = new THREE.Mesh(geometry, material)
    m.position.set(x, y, z)
    m.castShadow = m.receiveShadow = true
    rig.add(m)
    return m
  }

  const outline = plateShape(2.25, 2.5, 0.5)
  outline.holes.push(slotPath(0.2))
  const plate = new THREE.ExtrudeGeometry(outline, { depth: 0.26, bevelEnabled: true, bevelSize: 0.05, bevelThickness: 0.05, bevelSegments: 5, curveSegments: 24 })
  plate.rotateX(-Math.PI / 2)
  add(plate, new THREE.MeshStandardMaterial({ color: '#2b2d31', metalness: 1, roughness: 0.42 }), 0, -0.31, 0)
  const base = new THREE.ExtrudeGeometry(plateShape(2.1, 2.35, 0.45), { depth: 0.3, bevelEnabled: false, curveSegments: 24 })
  base.rotateX(-Math.PI / 2)
  add(base, new THREE.MeshStandardMaterial({ color: '#020202', roughness: 1, envMapIntensity: 0 }), 0, -0.9, 0)

  const steel = new THREE.MeshStandardMaterial({ color: '#c9ccd2', metalness: 1, roughness: 0.18 })
  for (const x of [-1.9, 1.9]) {
    for (const z of [-2.15, 2.15]) {
      add(new THREE.CylinderGeometry(0.1, 0.1, 0.05, 6), steel, x, 0.02, z)
    }
  }

  const names = Object.keys(SLOTS).filter(n => n !== 'neutral')
  const labels = names.map(name => {
    const c = document.createElement('canvas')
    c.width = 512
    c.height = 128
    const texture = new THREE.CanvasTexture(c)
    texture.colorSpace = THREE.SRGBColorSpace
    texture.anisotropy = 8
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1.36, 0.34), new THREE.MeshBasicMaterial({ map: texture, transparent: true, toneMapped: false }))
    mesh.rotation.x = -Math.PI / 2
    const [x, z] = SLOTS[name]
    mesh.position.set(x * 1.02, 0.005, z < 0 ? -2.2 : 1.72)
    rig.add(mesh)
    return { name, c, texture }
  })
  function paint(gear) {
    for (const { name, c, texture } of labels) {
      const ctx = c.getContext('2d')
      ctx.clearRect(0, 0, 512, 128)
      ctx.font = '700 84px Archivo, sans-serif'
      ctx.textAlign = 'center'
      ctx.textBaseline = 'middle'
      ctx.fillStyle = name === gear ? '#ff5a42' : '#c3c7cd'
      ctx.fillText(LABELS[name] || name, 256, 64)
      texture.needsUpdate = true
    }
  }

  const PIVOT = new THREE.Vector3(0, -8, 0)
  const TOP = 0.8
  const stick = add(new THREE.CylinderGeometry(0.075, 0.095, 1, 24), steel, 0, 0, 0)
  const knob = new THREE.Group()
  knob.scale.setScalar(0.88)
  rig.add(knob)
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.5, 64, 48), new THREE.MeshPhysicalMaterial({ color: RED, roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.06 }))
  ball.castShadow = true
  const look = face()
  knob.add(ball, look.group)

  const from = new THREE.Vector3(), slot = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0), along = new THREE.Vector3(), eye = new THREE.Vector3()
  function place(x, z) {
    slot.set(x, 0, z)
    along.copy(slot).sub(PIVOT).normalize()
    knob.position.copy(PIVOT).addScaledVector(along, (TOP - PIVOT.y) / along.y)
    from.copy(slot).addScaledVector(along, -0.7)
    const length = from.distanceTo(knob.position)
    stick.position.copy(from).addScaledVector(along, length / 2)
    stick.scale.y = length
    stick.quaternion.setFromUnitVectors(up, along)
  }

  // Shifting follows the slots: out to the middle rail, across, then in.
  let at = [0, 0], path = null, started = 0, frame = 0
  const turn = { x: 0, y: 0, tx: 0, ty: 0 }
  const ease = t => (t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2)

  function draw(now) {
    frame = 0
    let busy = false
    if (path) {
      const t = Math.min((now - started) / path.ms, 1)
      let d = ease(Math.max(t, 0)) * path.length
      for (const [a, b, l] of path.legs) {
        const k = l ? Math.min(d / l, 1) : 1
        at = [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]
        d -= l
        if (d <= 0) break
      }
      if (t >= 1) path = null
      else busy = true
    }
    turn.x += (turn.tx - turn.x) * 0.1
    turn.y += (turn.ty - turn.y) * 0.1
    if (Math.abs(turn.tx - turn.x) + Math.abs(turn.ty - turn.y) > 0.002) busy = true
    rig.rotation.set(turn.y * 0.1, turn.x * 0.22, 0)
    place(...at)
    rig.updateMatrixWorld()
    knob.lookAt(eye.copy(camera.position))
    look.look(turn.x, -turn.y)
    renderer.render(scene, camera)
    if (busy) wake()
  }
  function wake() {
    frame ||= requestAnimationFrame(draw)
  }

  function resize() {
    const { clientWidth: w, clientHeight: h } = canvas
    if (!w || !h) return
    renderer.setSize(w, h, false)
    camera.aspect = w / h
    // Back off until the whole plate fits the narrower side.
    const fit = Math.max(5.9, 5.3 / camera.aspect)
    const distance = fit / 2 / Math.tan((camera.fov * Math.PI) / 360)
    camera.position.set(0, distance * 0.88, distance * 0.475)
    camera.lookAt(0, 0, 0.1)
    camera.updateProjectionMatrix()
    wake()
  }
  new ResizeObserver(resize).observe(canvas)

  if (!still.matches) {
    addEventListener('pointermove', e => {
      turn.tx = (e.clientX / innerWidth) * 2 - 1
      turn.ty = (e.clientY / innerHeight) * 2 - 1
      wake()
    }, { passive: true })
  }

  look.mood('neutral')
  paint('neutral')
  resize()
  return function shift(gear) {
    const end = SLOTS[gear]
    const stops = at[0] === end[0] ? [at, end] : [at, [at[0], 0], [end[0], 0], end]
    const legs = stops.slice(1).map((b, i) => [stops[i], b, Math.hypot(b[0] - stops[i][0], b[1] - stops[i][1])])
    const length = legs.reduce((sum, leg) => sum + leg[2], 0)
    look.mood(gear)
    paint(gear)
    if (still.matches || !length) at = end
    else {
      path = { legs, length, ms: 260 + length * 130 }
      started = performance.now()
    }
    wake()
  }
}
