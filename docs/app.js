const stage = document.getElementById('stage')
const verdict = document.getElementById('verdict')
const picks = [...document.querySelectorAll('.picks button')]
const tabs = [...document.querySelectorAll('[role=tab]')]
let shift = () => {}

function show(gear, sure, pressed) {
  stage.dataset.gear = gear
  shift(gear)
  picks.forEach(b => b.setAttribute('aria-pressed', String(b === pressed)))
  const pick = document.createElement('strong')
  const why = document.createElement('span')
  pick.textContent = gear === 'haiku' ? 'Ask Haiku' : `Effort: ${gear}`
  why.textContent = gear === 'haiku' ? `The trained model was only ${sure}% sure.` : `The trained model was ${sure}% sure.`
  verdict.replaceChildren(pick, why)
}

picks.forEach(b => {
  b.setAttribute('aria-pressed', 'false')
  b.addEventListener('click', () => show(b.dataset.gear, b.dataset.sure, b))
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
