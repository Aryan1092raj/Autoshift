const SLOTS = {
  low: [130, 180], medium: [130, 400], high: [260, 180], xhigh: [260, 400], max: [390, 180], haiku: [390, 400], neutral: [260, 290],
}
const EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max']

// A copy of judge/autoshift_judge/heuristic.py for a first prompt at medium effort; judge/tests/test_site.py compares them.
const NAMED = /\b(low|medium|high|xhigh|x-high|max|maximum)\s+effort\b|\beffort\s*(?:[:=]|to|at)?\s*(low|medium|high|xhigh|max)\b/gi
const NEGATION = /\b(not|no|don'?t|never|without|instead of)\b/i
const FOLLOW_UP = /^\s*(go|ok(ay)?|yes|yep|sure|continue|do it|proceed|y|k)\s*[.!]?\s*$/i
const RULES = [
  [/\b(ultrathink|think (really )?hard|be thorough|deep dive)\b/i, 'xhigh', 3],
  [/\b(quick question|briefly|one[- ]liner|tl;?dr)\b/i, 'low', 2.5],
  [/\b(whole|entire|all of the|every) (repo|codebase|project|drive|folder|file)s?\b/i, 'xhigh', 2],
  [/\b(architect(ure)?|redesign|migrat(e|ion)|rewrite|refactor)\b/i, 'high', 1.5],
  [/\b(race condition|deadlock|memory leak|flaky|intermittent|segfault|heisenbug)\b/i, 'high', 2],
  [/\b(debug|investigate|root cause|why (does|is|did)|figure out)\b/i, 'high', 1],
  [/\b(implement|build|add (a|an|the)? ?feature|write tests?|set up|integrate)\b/i, 'medium', 1],
  [/\b(fix|bug|error|failing|broken)\b/i, 'medium', 0.8],
  [/\b(rename|typo|format|bump|lint|comment)\b/i, 'low', 1.2],
  [/^\s*(what|who|when|where|which|is|are|does|can) [^?]{0,80}\?\s*$/i, 'low', 1.5],
  [/\b(explain|what does|meaning of|define)\b/i, 'low', 1],
  [/\b(thanks|thank you|cool|nice|great)\b[.!]*\s*$/i, 'low', 2],
]

function judge(text) {
  const msg = text.trim()
  for (const m of msg.matchAll(NAMED)) {
    if (NEGATION.test(msg.slice(Math.max(0, m.index - 20), m.index))) continue
    const effort = (m[1] || m[2]).toLowerCase().replace('x-high', 'xhigh').replace('maximum', 'max')
    return { effort, sure: 0.96 }
  }
  if (FOLLOW_UP.test(msg)) return { effort: 'medium', sure: 0.8 }

  const scores = { low: 0.2, medium: 0.2, high: 0.2, xhigh: 0.2, max: 0.2 }
  let hits = 0
  for (const [pattern, effort, weight] of RULES) {
    if (pattern.test(msg)) {
      scores[effort] += weight
      hits++
    }
  }
  const words = msg.split(/\s+/).filter(Boolean).length
  if (words > 120) scores.high += 1
  else if (words > 40) scores.medium += 0.6
  else if (words <= 6 && !hits) scores.low += 0.6
  if (msg.split('\n- ').length + msg.split('\n1.').length - 2 >= 3) scores.high += 0.8
  if (!hits) scores.medium += 0.5

  const total = EFFORTS.reduce((sum, e) => sum + scores[e], 0)
  const effort = EFFORTS.reduce((best, e) => (scores[e] > scores[best] ? e : best))
  return { effort, sure: scores[effort] / total }
}

const PICKS = [
  ['what does git rebase -i do?', 'low'],
  ['rename getUser to fetchUser in src/api.ts', 'low'],
  ['fix the failing test in tests/test_auth.py', 'medium'],
  ['add pagination to the /orders endpoint with tests', 'high'],
  ['refactor the payment module to use the new event bus and migrate the old handlers', 'xhigh'],
  ['there is an intermittent deadlock in the worker pool under load, find the root cause', 'xhigh'],
  ['go through the whole codebase and design a plugin architecture, then implement it', 'xhigh'],
  ['thanks!', 'low'],
]

function start() {
  const gate = document.getElementById('gate')
  const knob = document.getElementById('knob')
  const verdict = document.getElementById('verdict')
  const input = document.getElementById('prompt')
  const examples = [...document.querySelectorAll('.examples button')]
  const still = matchMedia('(prefers-reduced-motion: reduce)')
  let at = 'neutral'

  function shift(gear) {
    const [x0, y0] = SLOTS[at]
    const [x1, y1] = SLOTS[gear]
    const rail = SLOTS.neutral[1]
    const stops = x0 === x1 ? [[x0, y0], [x1, y1]] : [[x0, y0], [x0, rail], [x1, rail], [x1, y1]]
    const frames = stops.map(([x, y]) => ({ transform: `translate(${x}px, ${y}px)`, easing: 'cubic-bezier(0.3, 0, 0.1, 1)' }))
    knob.getAnimations().forEach(a => a.cancel())
    knob.style.transform = frames[frames.length - 1].transform
    if (!still.matches && gear !== at) knob.animate(frames, { duration: 230 * (stops.length - 1) })
    gate.dataset.gear = gear
    at = gear
  }

  function show(gear, sure, judgeName, pressed) {
    shift(gear)
    examples.forEach(b => b.setAttribute('aria-pressed', String(b === pressed)))
    const pick = document.createElement('strong')
    pick.textContent = gear === 'haiku' ? 'Ask Haiku.' : `Effort: ${gear}.`
    verdict.replaceChildren(pick, ` The ${judgeName} was ${sure}% sure${gear === 'haiku' ? ', so it hands this one over' : ''}.`)
  }

  examples.forEach(b => {
    b.title = b.textContent
    b.setAttribute('aria-pressed', 'false')
    b.addEventListener('click', () => {
      input.value = b.textContent
      show(b.dataset.gear, b.dataset.sure, 'trained model', b)
    })
  })

  document.getElementById('try').addEventListener('submit', event => {
    event.preventDefault()
    if (!input.value.trim()) return
    const example = examples.find(b => b.textContent === input.value.trim())
    if (example) return example.click()
    const { effort, sure } = judge(input.value)
    show(sure < 0.5 ? 'haiku' : effort, Math.floor(sure * 100), 'rules judge')
  })

  const rows = PICKS.map(([prompt, effort]) => {
    const row = document.createElement('tr')
    const head = document.createElement('th')
    head.scope = 'row'
    head.textContent = prompt
    row.append(head)
    for (const e of EFFORTS.slice(0, 4)) {
      const cell = row.insertCell()
      if (e === effort) {
        const label = document.createElement('span')
        label.className = 'sr'
        label.textContent = 'picked'
        cell.append(document.createElement('i'), label)
      }
    }
    return row
  })
  document.getElementById('picks').append(...rows)

  const copy = document.getElementById('copy')
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(document.getElementById('command').textContent)
      copy.textContent = 'Copied'
    } catch {
      getSelection().selectAllChildren(document.getElementById('command'))
      copy.textContent = 'Selected, now copy'
    }
    setTimeout(() => { copy.textContent = 'Copy commands' }, 2000)
  })

  setTimeout(() => { if (at === 'neutral') shift('high') }, 500)
}

if (typeof document === 'undefined') module.exports = { judge }
else start()
