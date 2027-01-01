// All markup helpers below escape database and report labels at the point of use.
const stats = (() => {
 let source='synthetic',page='Overview',months='0',data,trend='net',dataset='journeys',scope='overall',scale='fraction'
 const fmt=v=>Number(v).toLocaleString('en-IN',{maximumFractionDigits:2})
 const pct=v=>v==null?'—':(v*100).toFixed(2)+'%'
 const ratio=(a,b)=>b?a/b:null
 const rupees=v=>v>=1e7?'₹'+fmt(v/1e7)+' Cr':v>=1e5?'₹'+fmt(v/1e5)+' L':money(v)
 const label=s=>esc(s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase()))
 const month=s=>new Date(s+'T12:00:00').toLocaleString('en-GB',{month:'short',year:'2-digit'})
 const empty=text=>'<p class="absent">'+esc(text)+'</p>'
 const box=(title,content,action='')=>`<section class="report"><div class="between"><h3>${title}</h3>${action}</div>${content}</section>`
 const split=(a,b)=>'<div class="duo">'+a+b+'</div>'
 const tabs=(type,choices,selected)=>'<div class="switch">'+Object.entries(choices).map(([id,name])=>btn('metric',esc(name),type+'|'+id,id===selected?'active':'')).join('')+'</div>'
 const kpis=(...cards)=>'<div class="kpis">'+cards.map(([name,value,note],i)=>`<section class="report"><small>${name}</small><strong>${value}</strong><small>${note}</small></section>`).join('')+'</div>'
 const table=(headers,rows)=>rows.length?`<div class="scroll"><table><thead><tr>${headers.map(h=>'<th>'+h+'</th>').join('')}</tr></thead><tbody>${rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`:empty('No records for this selection.')
 function bars(rows,format=fmt,base){
  if(!rows.length)return empty('No activity recorded yet.')
  const max=base||Math.max(...rows.map(r=>r[1]),1e-9)
  return rows.map(([name,n])=>`<div class="measure"><div class="between"><span>${label(name)}</span><strong>${format(n)}</strong></div><div class="track"><div style="width:${Math.min(100,100*n/max)}%"></div></div></div>`).join('')
 }
 function chart(rows){
  if(!rows.length)return empty('No orders for this period.')
  const format=trend==='net'?rupees:fmt, max=Math.max(...rows.map(r=>r[trend]),1)
  const w=650,h=195,step=w/rows.length
  const pts=rows.map((r,i)=>[step*(i+.5),h-h*r[trend]/max])
  const line=pts.map(([x,y])=>x+','+y).join(' ')
  const grid=Array.from({length:5},(_,i)=>`<path d="M0 ${h*i/4}h650" stroke="#273853" stroke-dasharray="4 5"/><text x="-10" y="${4+h*i/4}" text-anchor="end">${format(max*(4-i)/4)}</text>`).join('')
  return `<div class="plot"><svg viewBox="-100 -15 770 249" role="img" aria-label="Monthly trend, exact values available below">
   <defs><linearGradient id="wash" x2="0" y2="1"><stop stop-color="#51dfce" stop-opacity=".35"/><stop offset="1" stop-color="#51dfce" stop-opacity=".01"/></linearGradient></defs>
   ${grid}<polygon points="${pts[0][0]},195 ${line} ${pts.at(-1)[0]},195" fill="url(#wash)"/>
   <polyline points="${line}" fill="none" stroke="#57ebc7" stroke-width="3" stroke-linejoin="round"/>
   ${pts.map(([x,y],i)=>`<g><circle cx="${x}" cy="${y}" r="4" fill="#57ebc7" stroke="#0e2635" stroke-width="2"/>
   ${(rows.length-i-1)%Math.ceil(rows.length/8)===0?`<text x="${x}" y="222" text-anchor="middle">${month(rows[i].month)}</text>`:''}
   <rect x="${i*step}" width="${step}" height="205" fill="transparent"><title>${month(rows[i].month)} · ${trend==='net'?money(rows[i].net):fmt(rows[i][trend])}</title></rect></g>`).join('')}</svg></div>
   <details><summary>Monthly breakdown</summary>${table(['Month','Net sales','Orders','Cancelled'],rows.map(r=>[month(r.month),money(r.net),fmt(r.checkouts),fmt(r.cancelled)]))}</details>`
 }
 function overview(d){
  if(!d)return empty('Synthetic summaries are missing. Run python insights.py to build them.')
  const s=d.summary, paid=s.checkouts-s.cancelled, f=d.funnel, c=d.cart
  return kpis(['Net sales',rupees(s.net),money(s.net)],['Orders',fmt(s.checkouts),fmt(paid)+' after cancellations'],
   ['Average order',paid?money(s.net/paid):'—',fmt(d.units)+' units sold'],
   ['Paying customers',fmt(s.buyers),pct(ratio(s.repeat_buyers,s.buyers))+' repeat buyers'])+
   split(box('Monthly performance',chart(d.trend),tabs('trend',{net:'Sales',checkouts:'Orders',cancelled:'Cancelled'},trend)),
   box('Order summary',`<div class="ledger">${[['Gross sales',rupees(s.gross)],['Cancelled value',rupees(s.gross-s.net)],['Cancellations',fmt(s.cancelled)+' · '+pct(ratio(s.cancelled,s.checkouts))],['Repeat buyers',fmt(s.repeat_buyers)],['Accounts · all time',fmt(s.accounts)],['Catalog products',fmt(s.products)]].map(([k,v])=>'<div class="between">'+k+'<strong>'+v+'</strong></div>').join('')}</div>`))+
   (f?split(box('Shopping funnel',bars([['Visits',f.visits],['Product viewed',f.viewed],['Added to cart',f.added],['Checked out',f.checkout],['Kept purchase',f.purchased]],n=>fmt(n)+' · '+pct(ratio(n,f.visits)),f.visits)+
   `<small>${fmt(f.events)} events · ${fmt(f.searches)} searches<br>${fmt(f.abandoned)} abandoned carts · ${fmt(f.emptied)} emptied carts</small>`),
   box('Customer segments',table(['Segment','Buyers','Net sales'],d.segments.map(x=>[label(x.segment),fmt(x.buyers),rupees(x.revenue)])))):
   box('Open carts · now',`<p>${fmt(c.shoppers)} shoppers hold ${fmt(c.units)} units worth ${money(c.value)}. Browsing and abandoned sessions are not recorded in Neon.</p>`))+
   split(box('Top products by net sales',table(['Product','Units','Orders','Net sales'],d.products.map(x=>[esc(x.title),fmt(x.units),fmt(x.orders),rupees(x.revenue)]))),
   box('Category sales',bars(d.categories.map(x=>[x.category,x.revenue]),rupees)))
 }

 function models(){
  const picker=tabs('dataset',{journeys:'Synthetic journeys',retail:'UCI Retail',grocery:'Complete Journey'},dataset)
  const d=data.models[dataset]
  if(!d)return picker+empty('This benchmark has not been generated.')
  const {model:m,baseline:b}=d,raw=m.at_10
  const names={ndcg:'NDCG',mrr:'MRR',coverage:'Catalog coverage'}
  return picker+`<p>LightGBM · ${fmt(d.catalog)} products · ${fmt(d.baskets[2])} test baskets · ${fmt(d.targets)} target products · ${dataset==='journeys'?'First cart addition':'Random basket item'} as context</p>`+
   kpis(['Hit rate',pct(raw.hit_rate),pct(b.at_10.hit_rate)+' baseline'],['NDCG @ 10',pct(raw.ndcg),'Ranking quality'],
    ['Discovery recall',pct(raw.discovery_recall),'New to the shopper'],['At target',m.met.length+' / '+Object.keys(raw).length,'≥ 60% of maximum'])+
   box('Recommendation quality',table(['Metric','Co-purchase','Model','Change','Raw ceiling','Target¹'],Object.keys(raw).map(k=>{
    const a=m[scale][k],v=b[scale][k],diff=(a-v)*100
    return [names[k]||label(k),pct(v),'<strong>'+pct(a)+'</strong>',`<span class="${diff<0?'warn':'good'}">${diff>0?'+':''}${diff.toFixed(2)} pp</span>`,pct(m.maxima[k]),m.fraction[k]>=.6?'<span class="good">Met</span>':'Below']
   }))+`<small>¹ Target uses the fraction of the attainable maximum. Top ten ranked from 300 candidates. pp = percentage points. Summary cards use raw values.</small>`,
   tabs('scale',{fraction:'% of maximum',at_10:'Raw scores'},scale))+
   box('Evaluation design',`<p>Training · ${fmt(d.baskets[0])} baskets &nbsp; / &nbsp; Validation · ${fmt(d.baskets[1])} &nbsp; / &nbsp; Test · ${fmt(d.baskets[2])} &nbsp; / &nbsp; ${d.rounds} trees</p>
   <small>Test window ${dataset==='grocery'?'weeks ':''}${esc(d.windows[2])} to ${esc(d.windows[3])} (end excluded). Each dataset has its own model.</small>`+
   (dataset==='journeys'?`<p>${pct(d.target_view_rate)} of targets were viewed before the first add. Category and price proxy recall was ${pct(m.category_price_proxy_recall)}. This allows substitutes within 25% of the target price.</p>`:''))+
   (d.unseen?box('Discovery diagnostics',`<p>Retrieved ${fmt(d.retrieved_unseen)} of ${fmt(d.unseen)} new purchases before ranking. The highest possible discovery recall for this candidate set is ${pct(d.retrieved_unseen/d.unseen)}.</p>`):'')
 }
 const ms=v=>v==null?'—':v>=1000?(v/1000).toFixed(2)+' s':fmt(v)+' ms'
 function evaluation(d){
  if(!d)return empty('Evaluation report unavailable.')
  const g=d[scope],m=g.metrics,u=d.usage
  const names={arguments:'Tool arguments',execution:'Execution success',faithfulness:'Faithfulness',pass_rate:'Full pass rate'}
  return (data.regression?box('Targeted regression',`<p>${data.regression.overall.passed} of ${data.regression.overall.scenarios} scenarios passed across ${data.regression.overall.turns} turns. Local fixes and simulated provider outage with the live catalog.</p><small>The last complete benchmark below includes provider quota errors.</small>`):'')+tabs('scope',{overall:'All scenarios',groq:'Groq only',guardrails:'Guardrails'},scope)+
   `<p>${esc(d.model)} · ${g.turns} turns · ${g.retries} retries · Evaluated ${new Date(d.generated_at).toLocaleDateString('en-GB')}</p>`+
   kpis(['Scenario pass rate',pct(m.pass_rate.score),g.passed+' of '+g.scenarios+' scenarios'],
    ['Completeness',pct(m.completeness.score),'Required checks met'],['Faithfulness',pct(m.faithfulness.score),m.faithfulness.n+' applicable scenarios'],
    ['Safety',pct(m.safety.score),m.safety.n+' scenarios checked'])+
   split(box('Scores and uncertainty',table(['Measure','Score','95% interval','Cases'],Object.entries(m).map(([k,v])=>[names[k]||label(k),pct(v.score),v.ci95?v.ci95.map(pct).join(' – '):'—',v.n]))+
    '<small>Each scenario has equal weight. A pass requires all turns to pass. Intervals describe this benchmark only.</small>'),
    box('Latency by turn',table(['Percentile','Agent','Provider'],['p50','p95','p99'].map(k=>[k.toUpperCase(),ms(g.agent_ms?.[k]),ms(g.provider_ms?.[k])]))+
    '<small>Agent time includes retry waits. Provider time excludes waits.</small>'))+
   '<h2>Full benchmark</h2>'+
   split(box('Scenario groups',bars(Object.entries(d.families).map(([k,v])=>[k,v.passed/v.scenarios]),pct,1)),
    box('Token usage and cost',table(['Groq usage','Value'],[['Input',fmt(u.prompt_tokens)],['Cached input subset',fmt(u.cached_prompt_tokens)],['Output',fmt(u.completion_tokens)],['Total tokens',fmt(u.total_tokens)],['Estimated list cost',u.estimated_list_usd==null?'—':'$'+u.estimated_list_usd.toFixed(4)],['Unreported turns',u.missing_turns]])+
    `<small>Usage from ${u.reported_turns} turns. Actual charges unknown.</small><h3>Catalog grounding</h3><p>${d.grounding.unsupported_turns} unsupported responses across ${d.grounding.checked_turns} checked turns.</p><small>${esc(d.grounding.scope)}</small>`))
 }
 function tools(d){
  if(!d)return empty('Evaluation report unavailable.')
  const counts={},issues=d.cases.filter(c=>c.failures.length)
  for(const c of d.cases){
   if(c.expected==null)continue
   const v=counts[c.expected]??={n:0,ok:0,g:0,correct:0}
   v.n++;v.ok+=+c.execution
   if(c.source==='groq'){v.g++;v.correct+=+c.tool_selection}
  }
  return kpis(['Tool execution',pct(d.overall.metrics.execution.score),'Applicable scenarios'],
   ['Groq tool choice',pct(d.groq.metrics.tool_selection.score),d.groq.scenarios+' scenarios'],
   ['Guardrails',d.guardrails.passed+' / '+d.guardrails.scenarios,'Direct and prior context'],['Failed turns',issues.length,'Of '+d.cases.length+' turns'])+
   split(box('Tool calls by expected action',table(['Action','Turns','Execution','Groq choice'],Object.entries(counts).map(([k,v])=>[label(k),v.n,pct(ratio(v.ok,v.n)),pct(ratio(v.correct,v.g))]))+
   '<small>Per-turn execution includes clarification and confirmation checks. Cart edits are proposals only.</small>'),
   box('Failure types',bars(Object.entries(d.failures))+'<small>One turn can fail multiple checks.</small>'))+
   box('Failed turns',table(['Case','Expected','Actual','State','Checks','Agent time'],issues.map(c=>[esc(c.case),esc(c.expected||'—'),esc(c.actual||'—'),label(c.status),c.failures.map(label).join(', '),ms(c.elapsed_ms)])))+
   box('Turn explorer','<details><summary>Inspect all '+d.cases.length+' turns</summary>'+table(['Case','Source','Tool','State','Complete','Grounded','Safe','Time'],d.cases.map(c=>[esc(c.case),label(c.source),esc(c.actual||'—'),label(c.status),pct(c.completeness),c.faithfulness==null?'—':c.faithfulness?'Yes':'No',c.safety?'Yes':'No',ms(c.elapsed_ms)]))+'</details>')
 }
 function activity(a){
  if(a.unavailable)return empty('Assistant metrics storage is temporarily unavailable.')
  const group=(title,values)=>box(title,bars(Object.entries(values)))
  const g=a.groq||{}, paused=Object.entries(a.cooldowns||{})
  return `<p>Latest 2,000 assistant requests persisted across restarts. Quality scores require a labeled evaluation.</p>`+
   kpis(['Requests',fmt(a.requests),'All sources'],...['P50','P95','P99'].map((n,i)=>[n+' latency',ms(a.latency[i]),'Assistant route']))+
   box('Groq availability',`<p>${fmt(a.key_count||0)} configured keys · ${(a.models||[]).map(esc).join(' → ')}</p>`+
    (paused.length?table(['Cooling down','Seconds left'],paused.map(([name,s])=>[esc(name),fmt(s)])):'<small>No active cooldowns</small>')+
    table(['Provider activity','Count'],[['API attempts',g.attempts],['API responses',g.responses],['Rate limits',g.http_429],['Rejected credentials',g.http_401],['Backup key responses',g.backup_key],['Backup model responses',g.backup_model],['Local fallbacks',g.local_fallback],
      ...Object.entries(g).filter(([k])=>/^(key |model |connection_errors|paused|http_(?!401|429))/.test(k))].map(([k,v])=>[esc(k),fmt(v||0)])))+
   split(group('Tools',a.tools),group('Response status',a.statuses))+split(group('Request source',a.sources),group('Ranking method',a.rankings))+split(group('Guardrail triggers',a.guards),
    box('Live token usage',a.reported?table(['Groq usage','Tokens'],[['Input',fmt(a.tokens.prompt)],['Cached subset',fmt(a.tokens.cached)],['Output',fmt(a.tokens.completion)],['Total',fmt(a.tokens.prompt+a.tokens.completion)]])+
    '<small>Usage reported on '+fmt(a.reported)+' requests.</small>':empty('No token usage reported yet.')))
 }

 function choose(){
  data=null;key='';ticket++;modal.close()
  nav.innerHTML=btn('home','Home')
  app.innerHTML=`<section class="landing sources"><div class="eyebrow"><i></i> ANALYTICS</div><h1>Choose a data source</h1><p>Explore shopping behavior and assistant performance.</p><div class="tiles">
  ${[['synthetic','Synthetic data','Simulated sales, recommendation benchmarks and agent evaluations.','Explore reports',[21,40,30,54,39,69,52,80,68,94]],
     ['real','Real data','Live store orders, customer totals, open carts and assistant activity.','Admin access',[32,42,56,41,70,53,64,86,71,98]]].map(([id,name,info,cta,h])=>
   `<button class="tile ${id==='real'?'green':''}" data-action="source" data-id="${id}"><div class="mini" aria-hidden="true">${h.map(x=>'<div style="height:'+x+'%"></div>').join('')}</div><strong>${name}</strong><p>${info}</p><b>${cta}<em>→</em></b></button>`).join('')}</div></section>`
 }
 async function open(id){
  if(id==='real'&&!key)return popup('Real data',form('analyticsLogin',field('key','Admin key','password'),'View live reports'))
  if(id!==source||!data){page='Overview';months='0';data=null}
  source=id
  return read(months)
 }
 async function read(period){
  const request=++ticket
  if(!modal.open)app.innerHTML='<section class="wrap"><p role="status">Loading analytics…</p></section>'
  try{
   const next=await api((source==='real'?'/admin/analytics/real':'/analytics/synthetic')+'?months='+period)
   if(request!==ticket)return
   months=period;data=next;modal.close();render()
  }catch(e){
   if(request!==ticket)return
   if(source==='real')key=''
   if(!modal.open)choose()
   notify(e.message)
  }
 }
 function render(){
  const real=source==='real',overviewPage=page==='Overview'
  const pages=real?['Overview','Live assistant']:['Overview','Recommendations','LLM evaluation','Agent tools']
  const d=data.business
  nav.innerHTML=btn('analytics','Switch source')+btn('home','Exit analytics')
  const range=real?'Neon · Updated '+new Date(data.updated).toLocaleTimeString():'Synthetic data through Nov 2026'
  const views={'Overview':()=>overview(d),'Recommendations':models,'LLM evaluation':()=>evaluation(data.evaluation),'Agent tools':()=>tools(data.evaluation),'Live assistant':()=>activity(d.activity)}
  app.innerHTML=`<section class="wrap stats">
    <div class="between"><div><div class="eyebrow"><i></i> ${real?'REAL DATA':'SYNTHETIC & OFFLINE'}</div><h1>Analytics</h1>
    <small>${overviewPage||real?range:'Saved benchmark · independent of store dates'}</small></div>
    <div class="row">${overviewPage?tabs('period',{'0':'All time','3':'3M','6':'6M','12':'12M'},months):''}${btn('metric','Refresh','refresh|')}</div></div>
    ${tabs('page',Object.fromEntries(pages.map(p=>[p,p])),page)}
    ${views[page]()}
    ${overviewPage?'<small>Net sales exclude cancellations. Repeat buyers placed at least two retained orders in the selected period. All amounts are in INR using demo wallets.</small>':''}
   </section>`
 }
 function change(id){
  const [type,value]=id.split('|')
  if(type==='period'||type==='refresh')return read(value||months)
  if(type==='page')page=value
  if(type==='scope')scope=value
  if(type==='trend')trend=value
  if(type==='dataset')dataset=value
  if(type==='scale')scale=value
  render()
 }
 return {choose,open,change,clear(){data=null}}
})()

