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

function start() {
  const stage = document.getElementById('stage')
  const verdict = document.getElementById('verdict')
  const input = document.getElementById('prompt')
  const picks = [...document.querySelectorAll('.picks button')]
  const tabs = [...document.querySelectorAll('[role=tab]')]
  let shift = () => {}

  function show(gear, sure, judgeName, pressed) {
    stage.dataset.gear = gear
    shift(gear)
    picks.forEach(b => b.setAttribute('aria-pressed', String(b === pressed)))
    const pick = document.createElement('strong')
    const why = document.createElement('span')
    pick.textContent = gear === 'haiku' ? 'Ask Haiku' : `Effort: ${gear}`
    why.textContent = gear === 'haiku' ? `The ${judgeName} only ${sure}% sure.` : `The ${judgeName} ${sure}% sure.`
    verdict.replaceChildren(pick, why)
  }

  picks.forEach(b => {
    b.setAttribute('aria-pressed', 'false')
    b.addEventListener('click', () => show(b.dataset.gear, b.dataset.sure, 'trained model was', b))
  })

  document.getElementById('try').addEventListener('submit', event => {
    event.preventDefault()
    if (!input.value.trim()) return
    const { effort, sure } = judge(input.value)
    show(sure < 0.5 ? 'haiku' : effort, Math.floor(sure * 100), 'simple rules were')
  })

  function open(tab) {
    for (const t of tabs) {
      const on = t === tab
      t.setAttribute('aria-selected', String(on))
      t.tabIndex = on ? 0 : -1
      document.getElementById(t.getAttribute('aria-controls')).hidden = !on
    }
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => open(tab))
    tab.addEventListener('keydown', event => {
      const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: -1 }[event.key]
      if (to === undefined) return
      event.preventDefault()
      const next = tabs.at(to % tabs.length)
      open(next)
      next.focus()
    })
  })
  if (location.hash === '#install') open(document.getElementById('tab-install'))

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

  import('./scene.js')
    .then(({ createScene }) => createScene(document.getElementById('gate'), { still: matchMedia('(prefers-reduced-motion: reduce)') }))
    .then(run => {
      shift = run
      shift(stage.dataset.gear)
    })
    .catch(error => {
      console.warn('The 3D shifter needs WebGL; showing text only.', error)
      stage.classList.add('flat')
    })
}

if (typeof document === 'undefined') module.exports = { judge }
else start()
