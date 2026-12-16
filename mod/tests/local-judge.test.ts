// autoshift: tests for the local CPU judge that replaces Jev. The rest of the suite is effortless's own.
import { describe, expect, mock, test as baseTest } from 'claude-code/testing'
import type { On } from 'claude-code'
import type { Engine } from 'claude-code/testing'
import { effortTag, feedbackUrl, parseLocalAnswer, readConfig } from '../hooks/register'

type Opts = Parameters<typeof baseTest>[1]
// The local judge is autoshift's default (plugin.json); the minimal look keeps the band out of these tests.
const test = ((name: string, a: unknown, b?: unknown) => {
  const extra = (b === undefined ? {} : (a as Record<string, unknown>)) as Record<string, unknown>
  const opts = { ...extra, options: { layout: 'minimal', judge: 'local', ...((extra.options as object) ?? {}) } }
  return baseTest(name, opts as Opts, (b ?? a) as never)
}) as typeof baseTest

const USAGE = { input_tokens: 1, output_tokens: 1, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 }

/** What autoshift-judge answers on /v1/judge. */
const localReply = (effort: string, sure = 0.9) => {
  const probs: Record<string, number> = { low: 0, medium: 0, high: 0, xhigh: 0, max: 0 }
  probs[effort] = sure
  return JSON.stringify({ effort, effort_probs: probs, sure, ms: 4.2, model_version: 'test' })
}

function judgeSays(on: On, text: string) {
  const asked: string[] = []
  on('model.complete', (_$, e) => {
    asked.push(e.prompt)
    return { value: { isAnswered: true as const, text, usage: USAGE } }
  })
  return asked
}

function engine(on: On, env: Record<string, string> = {}, status?: (string | undefined)[]) {
  mock.store(on)
  mock.env(on, { EFFORTLESS_MODEL_UI: '1', ...env })
  on('prompt.submit', (_$, e) => ({ text: e.text }))
  on('ui.status', (_$, e) => {
    status?.push(e.text)
    return { value: undefined }
  })
  on('session.messages', () => ({ value: [] }) as never)
  on('session.model', () => ({ value: 'claude-opus-5-5' }))
  on('command.list', () => ({ value: [{ name: 'model' }, { name: 'effort' }] as never }))
}

function recordSteps(on: On) {
  const sent: { model: string; effort: unknown }[] = []
  on('turn.step', async function* (_$, e) {
    sent.push({ model: e.model, effort: e.effort })
    return { turnId: e.turnId, index: e.index, answer: '', toolUses: [], stopReason: 'end_turn', usage: null }
  })
  return sent
}

async function step($: Engine, effort: 'low' | 'medium' | 'high' | 'xhigh' | 'max' = 'high') {
  for await (const _ of $.turn.step({ turnId: 't1', index: 0, model: 'claude-opus-5-5', effort, messageCount: 1 })) {
    // drain
  }
}

describe('local judge', () => {
  test('decides the effort on its own, Haiku is not asked, the model is left alone', async ($, on) => {
    engine(on)
    mock.clock(on)
    const asked = judgeSays(on, '{"model":"haiku","effort":"low","why":"x"}')
    const calls: { url: string; body: Record<string, any> }[] = []
    on('http.fetch', (_$, e) => {
      calls.push({ url: e.url, body: JSON.parse(String(e.init?.body)) })
      return { value: { status: 200, ok: true, headers: {}, text: localReply('xhigh') } }
    })
    const sent = recordSteps(on)

    await $.prompt.submit({ text: 'refactor the whole auth layer', wait: false, origin: { kind: 'composer' } })
    await step($)

    expect(calls.length).toBe(1)
    expect(calls[0].url).toBe('http://127.0.0.1:8765/v1/judge')
    expect(calls[0].body.next_message).toBe('refactor the whole auth layer')
    expect(asked.length).toBe(0)
    expect(sent[0]).toEqual({ model: 'claude-opus-5-5', effort: 'xhigh' })
  })

  test('the URL comes from the settings first, then AUTOSHIFT_URL', { options: { localUrl: 'http://127.0.0.1:9999/v1/judge' } } as never, async ($, on) => {
    engine(on, { AUTOSHIFT_URL: 'http://127.0.0.1:1111/v1/judge' })
    mock.clock(on)
    judgeSays(on, '{"model":"haiku","effort":"low","why":"x"}')
    const urls: string[] = []
    on('http.fetch', (_$, e) => {
      urls.push(e.url)
      return { value: { status: 200, ok: true, headers: {}, text: localReply('low') } }
    })
    await $.prompt.submit({ text: 'what is 2+2', wait: false, origin: { kind: 'composer' } })
    expect(urls).toEqual(['http://127.0.0.1:9999/v1/judge'])
  })

  test('not running: Haiku judges that prompt', async ($, on) => {
    engine(on)
    mock.clock(on)
    const asked = judgeSays(on, '{"model":"sonnet","effort":"medium","why":"x"}')
    on('http.fetch', () => {
      throw new Error('connect ECONNREFUSED 127.0.0.1:8765')
    })
    const sent = recordSteps(on)
    await $.prompt.submit({ text: 'fix the failing test', wait: false, origin: { kind: 'composer' } })
    await step($)
    expect(asked.length).toBe(1)
    expect(sent[0].effort).toBe('medium')
  })

  test('slow past the timeout: Haiku judges, the prompt is held only briefly', async ($, on) => {
    engine(on)
    const mocked = mock.clock(on)
    const asked = judgeSays(on, '{"model":"sonnet","effort":"low","why":"x"}')
    on('http.fetch', () => new Promise(() => undefined) as never)
    const sent = recordSteps(on)
    const submitted = $.prompt.submit({ text: 'hej', wait: false, origin: { kind: 'composer' } })
    await mocked.advance(500)
    await submitted
    await step($)
    expect(asked.length).toBe(1)
    expect(sent[0].effort).toBe('low')
  })

  test('unsure: Haiku makes the call', async ($, on) => {
    engine(on)
    mock.clock(on)
    const asked = judgeSays(on, '{"model":"sonnet","effort":"high","why":"x"}')
    on('http.fetch', () => ({ value: { status: 200, ok: true, headers: {}, text: localReply('low', 0.3) } }))
    const sent = recordSteps(on)
    await $.prompt.submit({ text: 'first prompt', wait: false, origin: { kind: 'composer' } })
    await step($)
    await $.prompt.submit({ text: 'and now something else entirely', wait: false, origin: { kind: 'composer' } })
    await step($)
    expect(asked.length).toBeGreaterThanOrEqual(1)
  })
})

describe('local judge: parsing and settings', () => {
  test('parseLocalAnswer reads effort and sureness, keeps the model, and calls low odds unsure', () => {
    const current = { model: 'opus' as const, effort: 'medium' as const, why: '', by: 'local' as const }
    expect(parseLocalAnswer(localReply('high', 0.8), current)).toEqual({ model: 'opus', effort: 'high', why: '80% sure', sure: 0.8 })
    expect(parseLocalAnswer(localReply('max', 0.4), current)).toMatchObject({ effort: 'medium', why: 'unsure, keeping' })
    expect(parseLocalAnswer(JSON.stringify({ effort: 'high', sure: 0.7, defer: true }), current)).toMatchObject({ effort: 'medium', why: 'unsure, keeping' })
    expect(parseLocalAnswer(JSON.stringify({ effort: 'low' }), null)).toEqual({ model: 'sonnet', effort: 'low', why: '' })
    expect(parseLocalAnswer('{"effort":"huge"}', null)).toBeUndefined()
    expect(parseLocalAnswer('not json', null)).toBeUndefined()
  })

  test('readConfig knows the local judge and its URL', () => {
    expect(readConfig({ judge: 'local' }).judge).toBe('local')
    expect(readConfig({ localUrl: ' http://127.0.0.1:1/v1/judge ' }).localUrl).toBe('http://127.0.0.1:1/v1/judge')
  })

  test('feedbackUrl sits beside the judge address; effortTag names the effort and who picked it', () => {
    expect(feedbackUrl('http://127.0.0.1:8765/v1/judge')).toBe('http://127.0.0.1:8765/v1/feedback')
    expect(feedbackUrl('http://box:1/v1/judge/')).toBe('http://box:1/v1/feedback')
    expect(effortTag({ model: 'opus', effort: 'xhigh', why: '82% sure', by: 'local' })).toBe('◆ effort XHigh · local judge 82%')
    expect(effortTag({ model: 'opus', effort: 'low', why: 'your pick', by: 'manual' })).toBe('◆ effort Low · you')
    expect(readConfig({}).learn).toBe('on')
    expect(readConfig({ learn: 'off' }).learn).toBe('off')
  })
})

/** The local judge answers `effort` on /v1/judge and records what /v1/feedback receives. */
function localJudge(on: On, effort: string) {
  const judged: Record<string, any>[] = []
  const lessons: Record<string, any>[] = []
  on('http.fetch', (_$, e) => {
    const body = JSON.parse(String(e.init?.body))
    if (e.url.endsWith('/v1/feedback')) {
      lessons.push(body)
      return { value: { status: 200, ok: true, headers: {}, text: '{"ok":true}' } }
    }
    judged.push(body)
    return { value: { status: 200, ok: true, headers: {}, text: localReply(effort, 0.82) } }
  })
  return { judged, lessons }
}

describe('learning from your changes', () => {
  test('changing the effort after the local pick sends the judge a lesson', async ($, on) => {
    engine(on)
    mock.clock(on)
    judgeSays(on, '{"model":"opus","effort":"high","why":"x"}')
    const { judged, lessons } = localJudge(on, 'xhigh')
    recordSteps(on)

    await $.prompt.submit({ text: 'rename the button label', wait: false, origin: { kind: 'composer' } })
    await step($, 'xhigh')
    // You set Low in the app's effort picker: the next request carries it.
    await step($, 'low')

    expect(judged[0].learn).toBe(true)
    expect(lessons.length).toBe(1)
    expect(lessons[0]).toMatchObject({ next_message: 'rename the button label', effort: 'low', predicted: 'xhigh' })
  })

  test('with learning off nothing is sent and the judge is told not to use what it learned', { options: { learn: 'off' } } as never, async ($, on) => {
    engine(on)
    mock.clock(on)
    judgeSays(on, '{"model":"opus","effort":"high","why":"x"}')
    const { judged, lessons } = localJudge(on, 'xhigh')
    recordSteps(on)

    await $.prompt.submit({ text: 'rename the button label', wait: false, origin: { kind: 'composer' } })
    await step($, 'xhigh')
    await step($, 'low')

    expect(judged[0].learn).toBe(false)
    expect(lessons.length).toBe(0)
  })

  test('the prompt row shows the effort on every surface; the status line too', async ($, on) => {
    const status: (string | undefined)[] = []
    engine(on, {}, status)
    mock.clock(on)
    judgeSays(on, '{"model":"opus","effort":"high","why":"x"}')
    localJudge(on, 'xhigh')
    recordSteps(on)
    on('ui.render', { component: 'UserMessage' }, (h, e) => {
      const { Text } = h.ui.resolve(e)
      return Text({ children: e.props.text } as never) as never
    })
    on('ui.render', { component: 'StatusLine' }, (h, e) => {
      const { Text } = h.ui.resolve(e)
      return Text({ children: e.props.text } as never) as never
    })

    await $.prompt.submit({ text: 'refactor the auth layer', wait: false, origin: { kind: 'bridge' } as never })
    await step($, 'xhigh')

    for (const surface of ['terminal', 'desktop', 'mobile']) {
      const row = await $.ui.mount({ plugin: 'autoshift', surface, component: 'UserMessage',
        props: { text: 'refactor the auth layer', origin: { kind: 'composer' }, isExpanded: true } } as never)
      const shown = JSON.stringify(await row.drawn())
      expect(shown).toContain('refactor the auth layer')
      expect(shown).toContain('effort XHigh · local judge 82%')
      await row.unmount()
    }
    // A row it never judged is left as the engine draws it.
    const other = await $.ui.mount({ plugin: 'autoshift', surface: 'desktop', component: 'UserMessage',
      props: { text: 'something else', origin: { kind: 'composer' }, isExpanded: true } } as never)
    expect(JSON.stringify(await other.drawn())).not.toContain('effort')
    await other.unmount()
    // The status line's first row, above the person's own line, with no pinned "⚠ autoshift:" notice.
    const line = await $.ui.mount({ plugin: 'autoshift', surface: 'terminal', component: 'StatusLine',
      props: { text: 'me@host ~/repo', isManaged: false, isWorking: false, rows: 5 } } as never)
    expect(JSON.stringify(await line.drawn())).toContain('◆ effort XHigh · local judge 82%\\nme@host ~/repo')
    await line.unmount()
    expect(status.filter(Boolean)).toEqual([])
  })
})
