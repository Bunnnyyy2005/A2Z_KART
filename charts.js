const panel = byId('panel')
const unlock = byId('unlock')
const edit = byId('edit')
const picker = edit.querySelector('select')
const operatorKey = unlock.querySelector('input')

function append(parent, tag, text='', style='') {
  const element = document.createElement(tag)
  element.className = style
  element.textContent = text
  parent.append(element)
  return element
}
function card(title) {
  const section = append(byId('charts'), 'section')
  append(section, 'h3', title)
  return section
}
function bars(section, entries, total, color='#13816c') {
  for (const [name, count] of Object.entries(entries)) {
    const row = append(section, 'div', '', 'row')
    append(row, 'span', name)
    const fill = append(append(row, 'div', '', 'bar'), 'div')
    fill.style.width = (100 * count / total) + '%'
    fill.style.background = color
    append(row, 'b', count + ' / ' + total)
  }
}
function openPanel(title, admin) {
  byId('title').textContent = title
  byId('charts').replaceChildren()
  byId('status').textContent = ''
  unlock.hidden = !admin
  edit.hidden = true
  byId('settings').hidden = true
  panel.showModal()
}
panel.onclose = () => {
  unlock.reset()
  edit.reset()
  picker.replaceChildren()
  byId('charts').replaceChildren()
}
byId('results').onclick = async () => {
  openPanel('Intent classification', false)
  const response = await fetch('/report')
  if (!response.ok) {
    byId('status').textContent = 'Run evaluate_agent.py to generate the report.'
    return
  }
  const data = await response.json()
  byId('status').textContent = data.requests + ' synthetic requests · ' + data.families + ' wording families · 20 variations each'
  for (const key of ['base', 'lora']) {
    const matrix = data[key]
    const total = matrix.reduce((sum,row,i) => sum + row[i], 0)
    const title = key === 'base' ? 'Base model' : 'LoRA adapter'
    const section = card(title + ' · ' + (100 * total / data.requests).toFixed(1) + '%')
    const hits = Object.fromEntries(data.labels.map((label,i) => [label, matrix[i][i]]))
    bars(section, hits, data.requests / 6, key === 'base' ? '#7763aa' : '#13816c')
    append(section, 'p', 'Actual ↓   Predicted →')
    const grid = append(section, 'div', '', 'matrix')
    append(grid, 'span')
    for (const label of data.labels) append(grid, 'span', label.slice(0,3))
    matrix.forEach((row,i) => {
      append(grid, 'span', data.labels[i])
      row.forEach((n,j) => {
        const cell = append(grid, 'span', n)
        cell.title = data.labels[i] + ' → ' + data.labels[j]
        cell.style.background = 'rgba(' + (i === j ? '18,129,108,' : '218,97,58,') + (.04 + .65*n/200) + ')'
      })
    })
  }
  const components = card('DeepEval checks')
  for (const [name,[count,total]] of Object.entries(data.checks)) {
    if (!name.startsWith('holdout')) bars(components, {[name]:count}, total)
  }
}
byId('operator').onclick = () => openPanel('Store operations', true)
async function adminRequest(product, path='', method='GET') {
  const response = await fetch('/admin' + path, {
    method,
    headers:{'X-Admin-Key':operatorKey.value, 'Content-Type':'application/json'},
    body:product ? JSON.stringify(product) : undefined
  })
  if (!response.ok) throw Error(response.status === 403 ? 'Check your operator key.' : 'Check the product and connection.')
  return response.json()
}
async function refresh(event) {
  event.preventDefault()
  try {
    if (event.target === edit) {
      const product = Object.fromEntries(new FormData(edit))
      product.item_id = Number(picker.value) || null
      await adminRequest(product, '/products', 'POST')
    } else if (event.target === byId('remove')) {
      if (!picker.value || !confirm('Delete ' + picker.selectedOptions[0].text + '?')) return
      await adminRequest(undefined, '/products/' + picker.value, 'DELETE')
    } else if (event.target === byId('settings')) {
      await adminRequest({link:byId('settings').querySelector('input').value}, '/settings', 'POST')
    }
    const data = await adminRequest()
    byId('charts').replaceChildren()
    unlock.hidden = true
    edit.hidden = false
    byId('settings').hidden = false
    byId('settings').querySelector('input').value = data.link
    byId('status').textContent = data.users + ' customers · ' + data.items.length + ' products · ' + data.requests + ' recent requests'
    const routes = card('Model and tool routing')
    bars(routes, data.routes, data.requests)
    append(routes, 'small', data.errors + ' errors · ' + data.tokens + ' hosted tokens · $' + data.spend + ' estimated')
    const latency = card('Latency · p95 ' + (data.p95 ?? '—') + ' ms')
    const chart = append(latency, 'div', '', 'timeline')
    for (const ms of data.latency) {
      const bar = append(chart, 'div')
      bar.title = ms + ' ms'
      bar.style.height = Math.max(2, 100*ms/Math.max(...data.latency,1)) + '%'
    }
    append(latency, 'small', 'Recent requests · oldest to newest')
    const drift = Object.entries(data.drift).map(([tool,n]) => tool + ' ' + n + ' pp')
    append(latency, 'p', data.requests < 40 ? 'Drift needs 40 requests' : drift.join(', ') || 'No drift alert')
    const orders = card('Order lines')
    append(orders, 'p', 'Store vault · ₹' + data.revenue)
    bars(orders, data.orders, Object.values(data.orders).reduce((a,b) => a+b,0))
    const audit = card('Recent decisions')
    for (const [name, rows] of [['Recent accounts', data.accounts], ['Recent orders', data.recent]]) {
      const details = append(card(name), 'details')
      append(details,'summary','View records')
      for (const row of rows) append(details,'p',row.join(' · '))
    }
    for (const [message,date] of data.decisions) append(audit,'p',date + ' · ' + message)
    picker.replaceChildren(new Option('New product',''))
    for (const [id,name] of data.items) picker.add(new Option(name,id))
    picker.onchange = () => {
      const row = data.items.find(item => item[0] === Number(picker.value))
      for (const [i,name] of ['name','price','specs'].entries()) edit.elements.namedItem(name).value = row?.[i+1] ?? ''
    }
    picker.onchange()
  } catch (error) { byId('status').textContent = error.message }
}
unlock.onsubmit = edit.onsubmit = refresh
byId('remove').onclick = byId('settings').onsubmit = refresh
