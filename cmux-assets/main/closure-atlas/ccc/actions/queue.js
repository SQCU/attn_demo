(() => {
  'use strict'
  const find = id => document.getElementById(id)
  const query = new URLSearchParams(location.search)
  const rows = measurements.slice(1).map((cells, index) => ({
    index, ...Object.fromEntries(cells.map((v, j) => [measurements[0][j], v]))
  }))
  const num = (n, places = 0) => n.toLocaleString('en-US', {
    minimumFractionDigits: places, maximumFractionDigits: places
  })
  const ms = v => num(v, v < 1 ? 3 : 2)
  const duration = (r, key) => key === 'seconds' ? num(r.seconds, 3) + ' s' : ms(r[key]) + ' ms'
  const channel = r => {
    const [lanes, device] = r.plan.split('@')
    const hardware = device ? device + (r.expand === 'cpu' ? ' on GPU' : ' mixed') : 'CPU'
    return `<span class="route"><b>${lanes.replace('x', ' × ')}</b>${hardware}</span>`
  }
  const ruler = (length, label, extra = '') =>
    `<span class="ruler ${extra}"><span class="track"><i style="width:${length}%"></i></span><em>${label}</em></span>`

  function timeline(r) {
    const spans = deliveries.filter(([id]) => id === r.index)
    const extent = Math.max(...spans.map(a => a[5]))
    const scale = v => v * 100 / extent
    const interval = (a, b) => `<i style="left:${scale(a)}%;width:${scale(b-a)}%"></i>`
    find('trace').innerHTML = spans.map(([, file, start, first, tape, done]) => {
      const label = `${file} started at ${ms(start)} ms, first IDs at ${ms(first)} ms, complete at ${ms(tape)} ms, restored at ${ms(done)} ms`
      return `<div class="band" role="img" aria-label="${label}"><code>${file}</code><span>${interval(start, tape)}${interval(tape, done)}<b style="left:${scale(first)}%"></b></span></div>`
    }).join('')
    find('right').textContent = ms(extent) + ' ms'
    find('example').textContent = `${r.example_machine}, trial ${r.example_trial + 1}. This queue had the closest drain time to the median. Each line starts when the file is in memory.`
  }

  function select(r) {
    for (const button of find('routes').children)
      button.setAttribute('aria-pressed', Number(button.value) === r.index)
    const jobs = r.device_jobs ? ` · ${num(r.device_jobs)} of ${num(r.returned)} requests used a device channel` : ''
    find('detail').textContent = `${num(r.documents_s, 1)} documents/s · encode and decode overlapped for ${num(r.overlap, 1)}% of elapsed time${jobs}`
    find('delivery').innerHTML = [
      ['First declaration', 'first_ms'], ['First MiB of IDs', 'tape_mib_ms'],
      ['First restored file', 'first_done_ms'], ['All files checked', 'seconds']
    ].map(([title, key]) => `<dt>${title}</dt><dd>${duration(r, key)}</dd>`).join('')
    find('times').innerHTML = [
      ['First IDs', 'header'], ['Full encode', 'forward'], ['Decode', 'inverse'], ['Round trip', 'round']
    ].map(([title, field]) => `<tr><td>${title}</td>${[50,95,99].map(p => `<td>${ms(r[field+'_p'+p+'_ms'])}</td>`).join('')}</tr>`).join('')
    timeline(r)
  }

  const timings = clocks.slice(1).map(cells =>
    Object.fromEntries(cells.map((v, j) => [clocks[0][j], v])))
  const sections = [
    ['One operation at a time', [
      ['split:mtlio','Load for separate operations'],
      ['ready:mtlio','Load for resident forward'],
      ['split:parse','Parse source'],
      ['split:canonical','Write canonical bytes'],
      ['split:spell','Spell dictionary IDs']
    ]],
    ['Whole local operations', [
      ['ready:forward','Resident bytes → IDs'],
      ['through:stream','File → retained IDs'],
      ['delivery:delivery','File → released IDs'],
      ['ready:inverse','IDs → source bytes']
    ]],
    ['Two Macs over direct Mesh', [
      ['mesh:ingress','Receive source bytes'],
      ['mesh:forward','Remote → retained IDs'],
      ['mesh:released','Remote → released IDs'],
      ['mesh:round','Through inverse on receiver']
    ]]
  ]
  function phases(source) {
    const local = new Map(timings.filter(t => t.kind === source.kind && t.id_bytes === source.width)
      .map(t => [t.experiment + ':' + t.phase, t]))
    const groups = sections.slice()
    const direction = local.get('mesh:released').direction
    groups[2] = [sections[2][0] + ' · ' + direction, sections[2][1]]
    if (local.has('mesh:parse')) groups.push(['Separate operations on received bytes', [
      ['mesh:parse','Parse source'],
      ['mesh:canonical','Write canonical bytes'],
      ['mesh:spell','Spell dictionary IDs'],
      ['mesh:inverse','IDs → source bytes']
    ]])
    if (local.has('resident:ingress')) groups.push(['Sender starts with bytes in memory · ' + local.get('resident:ingress').direction, [
      ['resident:ingress','Receive source bytes'],
      ['resident:released','Remote → released IDs'],
      ['resident:round','Through inverse on receiver']
    ]])
    const unit = find('unit').value
    const value = t => unit === 'rate' ? source.physical / (t.ms * 1e6) : t[unit]
    const display = t => unit === 'ms' ? ms(t.ms) + ' ms'
      : unit === 'cpu' ? num(t.cpu, 2) + ' cores' : num(value(t), 3) + ' GB/s'
    const max = unit === 'cpu' ? 12 : Math.max(...groups.flatMap(([,group]) =>
      group.map(([key]) => value(local.get(key)))))
    find('clocks').innerHTML = groups.map(([title,group]) => {
      const bars = group.map(([key,label]) => {
        const t = local.get(key)
        return `<div class="clock"><a href="documents/${t.run}.tsv">${label}</a>`
          + ruler(value(t) / max * 100, display(t), t.direction !== 'local' ? 'mesh' : '')
          + `<span class="replicas">${t.samples} runs</span></div>`
      })
      return `<h3>${title}</h3>` + bars.join('')
    }).join('')
    const r = local.get('ready:forward')
    const s = local.get('delivery:delivery')
    const f = local.get('mesh:forward')
    const h = local.get('mesh:released')
    const u = local.get('resident:released')
    const rate = t => num(source.ids / (1e6 * t.ms), 2)
    const live = u ? ` With resident input on the sender, the receiver delivered ${rate(u)} billion IDs/s. Its first tape took ${ms(u.ready)} ms.` : ''
    const plan = t => t.plan.split('x')[0]
    find('phaseNote').textContent = `From memory, ${plan(r)} channels produced ${rate(r)} billion IDs/s. With continuous file reads, ${plan(s)} channels delivered ${rate(s)} billion IDs/s. The first prefix arrived at ${ms(s.first)} ms and the first complete tape at ${ms(s.ready)} ms. Over Mesh from a file, ${plan(f)} channels delivered ${rate(h)} billion IDs/s in one pass. The first complete tape arrived at ${ms(h.ready)} ms.${live} The separate retained run used ${f.windows} window${f.windows === 1 ? '' : 's'}. Each bar links to the individual runs.`
  }

  function show() {
    const metric = find('metric').value
    const group = rows.filter(r => r.kind === find('source').value && r.route === find('route').value).sort((a, b) => a[metric] - b[metric])
    const first = group[0]
    const max = group[group.length - 1][metric]
    const jobs = group.reduce((n, r) => n+r.returned, 0)
    const changes = group.reduce((n, r) => n+r.changed, 0)
    find('corpus').textContent =
      `${num(first.physical / 1e9, 3)} GB → ${num(first.ids / 1e9, 3)} billion ${first.width * 8}-bit IDs · ${num(first.ids * first.width / 1e9, 3)} GB per tape set`
    phases(first)
    find('deliveries').textContent =
      `${num(changes)} discrepancies in ${num(jobs)} round trips across ${group.length} measured schedule${group.length === 1 ? '' : 's'}.`
    const range = key => {
      const counts = group.map(r => r[key])
      return Math.min(...counts) === Math.max(...counts) ? counts[0] : Math.min(...counts) + '–' + Math.max(...counts)
    }
    find('scheduleNote').textContent =
      `Medians over ${range('trials')} runs per schedule on ${range('machines')} Macs. Each run processes all 1,024 files on one Mac. Choose a row for request times.`
    find('primary').textContent = find('metric').selectedOptions[0].label
    find('routes').replaceChildren(...group.map(r => {
      const button = document.createElement('button')
      button.className = 'grid'
      button.value = r.index
      button.innerHTML = channel(r) + ruler(r[metric]/max*100, duration(r, metric))
        + ruler(r.cpu/12*100, num(r.cpu, 2), 'cores')
      button.onclick = () => select(r)
      return button
    }))
    select(first)
  }

  const count = find('count')
  const first = find('first')
  const inScope = () => choices.filter(r => r[0] === Number(count.value))
  function spell() {
    const options = inScope()
    const [n, meta, id, hex, next, answers, replay] = options.find(r => r[2] === Number(first.value))
    const tiles = [[id, hex]]
    for (let j = hex.length / 2; j < n; j += 2) tiles.push([256, '0000'])
    const remainder = next ? 'Next IDs are ' + next.replaceAll(',', ', ') + '.' : 'This leaf closes here.'
    find('signs').innerHTML =
      `<p>${meta} metadata bytes admit first IDs ${options.map(r => r[2]).join(', ')}. ${remainder}</p>` +
      '<div class="tiles">' + tiles.map(([piece, bytes]) => {
        const signs = bytes.match(/../g).map(b => b === '00' ? '+1' : '−1').join(' ')
        return `<span>${piece}<i>${signs}</i></span>`
      }).join('') + '</div>' +
      `<p>${num(answers)} possible ${answers === 1 ? 'completion' : 'completions'} after ID ${id}. Re-encoding the example starts with ID ${replay}.</p>`
  }
  function populate() {
    const prior = Number(first.value || 1)
    const options = inScope().map(([, , id, hex]) => new Option(`${id} · ${hex.match(/../g).join(' ')}`, id))
    first.replaceChildren(...options)
    if (options.some(o => Number(o.value) === prior)) first.value = prior
    spell()
  }
  for (const value of new Set(choices.map(r => r[0]))) count.add(new Option(value, value))
  count.value = '3'
  count.onchange = populate
  first.onchange = spell
  for (const key of ['source', 'metric', 'route', 'unit']) {
    const menu = find(key)
    if (Array.from(menu.options).some(o => o.value === query.get(key))) menu.value = query.get(key)
    menu.onchange = show
  }
  show()
  populate()
})()
