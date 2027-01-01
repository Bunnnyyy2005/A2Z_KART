const $=s=>document.querySelector(s), app=$('#app'), nav=$('#nav'), modal=$('#modal')
const money=n=>Number(n).toLocaleString('en-IN',{style:'currency',currency:'INR'})
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const btn=(action,label,id='',cls='')=>`<button type="button" class="${cls}" data-action="${action}" data-id="${esc(id)}">${label}</button>`
const field=(name,label,type='text',value='',attrs='required')=>`<label>${label}<input name="${name}" type="${type}" value="${esc(value)}" ${attrs}></label>`
const form=(id,fields,label)=>`<form id="${id}">${fields}<button class="primary">${label}</button></form>`
let key='',categories=[],filters={},previous='',ticket=0,rows=[],section='products',offset=0,query='',timer
let suggestions=[],viewed=[]
function notify(text){
 if(modal.open){modal.querySelector('.error').textContent=text;return}
 $('#toast').textContent=text;clearTimeout(timer);timer=setTimeout(()=>$('#toast').textContent='',4200)
}
function popup(title,html){
 modal.innerHTML=`<div class="between"><h2>${esc(title)}</h2>${btn('close','×','','close')}</div>${html}<div role="alert" class="error"></div>`
 if(!modal.open)modal.showModal()
}
async function api(url,method='GET',body){
 const headers={'Content-Type':'application/json'}
 if(url.startsWith('/admin/'))headers['X-Admin-Key']=key
 else if(sessionStorage.token)headers.Authorization='Bearer '+sessionStorage.token
 const res=await fetch(url,{method,headers,body:JSON.stringify(body)})
 const data=await res.json()
 if(!res.ok){
  if(res.status===401 && sessionStorage.token){sessionStorage.removeItem('token');home()}
  throw Error(Array.isArray(data.detail)?data.detail[0].msg:data.detail||'Request failed')
 }
 return data
}
function home(){
 stats.clear()
 key='';previous='';viewed=[];filters={};ticket++;modal.close()
 nav.innerHTML=sessionStorage.token?btn('shop','Resume shopping')+btn('logout','Sign out'):btn('shop','Shopper sign in')
 app.innerHTML=$('#landing').innerHTML
}
function auth(register=false){
 popup(register?'Create account':'Shopper sign in',
 form(register?'register':'login',(register?field('name','Full name')+field('phone_no','Phone (optional)','tel','',''):'')+
 field('email','Email','email')+field('password','Password','password','','required minlength="8" maxlength="256"'),register?'Create account':'Sign in')+
 '<div class="stack">'+btn(register?'login':'register',register?'Already registered? Sign in':'Create a free account')+'</div>')
}
function options(selected){
 const names=new Map(categories.map(c=>[c.id,c]))
 function path(c){return (c.parent_id?path(names.get(c.parent_id))+' / ':'')+c.name}
 return categories.map(c=>[path(c),c.id]).sort().map(([name,id])=>`<option value="${id}" ${id==selected?'selected':''}>${esc(name)}</option>`).join('')
}
async function shop(){
 if(!sessionStorage.token)return auth()
 const user=await api('/auth/me')
 modal.close()
 nav.innerHTML=btn('wallet','Wallet · '+money(user.vault),'','active')+btn('orders','Orders')+btn('cart','Cart')+btn('logout','Sign out')
 app.innerHTML=`<div class="mobile">${btn('talk','Assistant')}${btn('browse','Catalog')}</div>
 <div class="split"><section class="panel chat"><div class="between"><h2><span>✦</span> Shopping assistant</h2>${btn('reset','New chat')}</div>
 <div class="chatlog" aria-live="polite"></div>
 <form id="chat" class="row"><input required maxlength="500" name="text" autocomplete="off" placeholder="Ask about products or a budget…"><button class="primary">Send</button></form></section>
 <div class="divider" role="separator" aria-label="Resize shopping assistant" aria-orientation="vertical" aria-valuemin="30" aria-valuemax="68" tabindex="0"></div>
 <section class="panel catalog"><div class="between"><button data-action="toggle" class="toggle" aria-expanded="true">Hide chat</button><h2>Product catalog</h2>${btn('filters','Filters')}</div>
 <form class="row" id="search"><input name="q" placeholder="Search products…" maxlength="150"><button>Search</button>${btn('clear','Reset')}</form>
 <div id="summary"></div><div class="scroll"><div class="grid"></div><div id="more"></div></div></section></div>`
 setupDivider()
 greeting(user.name)
 await Promise.all([load(),cartCount(),getCategories()])
}
async function getCategories(){if(!categories.length)categories=await api('/categories')}
function bubble(text,mine=false){
 const log=$('.chatlog');if(!log)return
 const node=document.createElement('div');node.className='bubble'+(mine?' mine':'');node.textContent=text
 log.append(node);log.scrollTop=log.scrollHeight;return node
}
function greeting(name=''){
 previous='';suggestions=[];viewed=[]
 $('.chatlog').innerHTML=''
 bubble('Hi'+(name?' '+name:'')+'! What are you looking for today? I can compare options, build a bundle or update your cart.')
 $('.chatlog').insertAdjacentHTML('beforeend','<div class="row">'+['Recommend for me','Gaming phone under ₹25000','Dell laptop, mouse and headphones under ₹65000','Show my cart'].map(s=>btn('prompt',s,s)).join('')+'</div>')
}
function photo(p,cls=''){return `<img class="${cls}" loading="lazy" src="${esc(p.image_url)}" alt="${esc(p.name)}">`}
async function load(start=0){
 const request=++ticket
 const params=new URLSearchParams({...filters,offset:start})
 if(!start){$('.grid').innerHTML='Loading…';$('.scroll').scrollTop=0}
 $('#more').innerHTML='';$('#search input').value=filters.q||''
 $('#summary').innerHTML='<small>'+Object.entries(filters).map(([k,v])=>esc(k.replaceAll('_',' ')+' · '+(k==='category_id'?categories.find(c=>c.id==v)?.name||v:v))).join(' &nbsp; ')+'</small>'
 const data=await api('/products?'+params)
 if(request!==ticket)return
 if(!start)$('.grid').innerHTML=data.items.length?'':'No matches. Try fewer filters.'
 suggestions=start?[...suggestions,...data.items]:data.items
 draw(data.items,start)
 if(data.next_offset)$('#more').innerHTML=btn('more','Load more',data.next_offset)
 return data.items
}
function draw(items,start=0){
 $('.grid').insertAdjacentHTML('beforeend',items.map((p,i)=>`<article>
 ${btn('detail',photo(p)+'<div class="title">'+(start+i+1)+'. '+esc(p.name)+'</div>',p.asin,'plain')}
 <small>${p.metadata.rating?'★ '+p.metadata.rating:'Unrated'}</small>
 <div class="between"><b>${money(p.price_inr)}</b>${btn('add','+ Add',p.asin,'primary')}</div></article>`).join(''))
}
function setupDivider(){
 const split=$('.split'), bar=$('.divider')
 function resize(value){
  const width=Math.max(30,Math.min(68,Math.round(value)))
  split.style.setProperty('--sidebar',width+'%')
  bar.setAttribute('aria-valuenow',width)
  localStorage.chatWidth=width
 }
 resize(Number(localStorage.chatWidth)||50)
 bar.onpointerdown=e=>bar.setPointerCapture(e.pointerId)
 bar.onpointermove=e=>{
  if(!bar.hasPointerCapture(e.pointerId))return
  const r=split.getBoundingClientRect()
  resize(100*(e.clientX-r.left-22)/(r.width-32))
 }
 bar.ondblclick=()=>resize(50)
 bar.onkeydown=e=>{
  if(['ArrowLeft','ArrowRight'].includes(e.key)){
   e.preventDefault()
   resize(Number(localStorage.chatWidth)+(e.key==='ArrowRight'?2:-2))
  }
 }
}
function comparison(items){
 const specs=items.map(p=>p.metadata.title_attributes||{})
 const fields=[...new Set(specs.flatMap(s=>Object.keys(s)))]
 const row=(key,values)=>'<tr><th>'+esc(key.replaceAll('_',' '))+'</th>'+values.map(v=>'<td>'+esc(v??'—')+'</td>').join('')+'</tr>'
 return '<div class="compare"><table><thead><tr><th>Option</th>'+items.map((p,i)=>'<th>'+btn('detail',(i+1)+'. '+esc(p.name.slice(0,42)),p.asin,'plain')+'</th>').join('')+
 '</tr></thead><tbody>'+row('Price',items.map(p=>money(p.price_inr)))+row('Rating',items.map(p=>p.metadata.rating))+
 row('Colors',items.map(p=>p.metadata.color_terms))+fields.map(k=>row(k,specs.map(s=>s[k]))).join('')+'</tbody></table></div>'
}
function choices(items){
 return '<div class="stack">'+items.map((p,i)=>btn('detail','<div class="title">'+(i+1)+'. '+esc(p.name)+'</div><b>'+money(p.price_inr)+'</b> <small>'+esc(p.reason||'')+'</small>',p.asin,'pick')).join('')+'</div>'
}
function cartText(data){
 return '<div class="stack">'+data.items.map((p,i)=>btn('detail',esc((i+1)+'. '+p.name.slice(0,50))+' · '+p.quantity+' × '+money(p.price_inr),p.asin)).join('')+
 '<b>Total · '+money(data.total)+'</b>'+btn('cart','Open cart')+'</div>'
}
function propose(node,action,items,quantity=1){
 const button=document.createElement('button')
 button.className='primary confirm'
 button.textContent=action==='add'?'Add to cart · '+money(items.reduce((n,p)=>n+p.price_inr*quantity,0)):'Confirm '+({clear:'clear cart',remove:'removal',set:'quantity change'})[action]
 button.onclick=()=>run(button,async()=>{
  const path=action==='clear'||action==='add'?'/cart':'/cart/'+items[0].asin
  const data=action==='add'?await api(path,'POST',{asins:items.map(p=>p.asin),quantity}):
   action==='set'?await api(path,'PUT',{quantity}):await api(path,'DELETE')
  count(data);button.remove()
  const reply=bubble('Cart updated.')
  reply.insertAdjacentHTML('beforeend',cartText(data))
  reply.scrollIntoView({block:'nearest'})
 })
 node.append(button)
}
async function ask(text){
 if($('#chat button').disabled||!text.trim())return
 $('#chat button').disabled=true;$('#chat').reset()
 if(/\b(password|passcode|otp)\b/i.test(text)){
  bubble('Use the secure checkout form for credentials.');$('#chat button').disabled=false;return
 }
 bubble(text,true)
 const pending=bubble('Working on it…')
 try{
  const r=await api('/assistant','POST',{text,previous,viewed,category:Number(filters.category_id)||null,results:suggestions.slice(0,240).map(p=>p.asin)})
  if(!pending.isConnected)return
  pending.textContent=r.reply
  if(r.basket)pending.insertAdjacentHTML('beforeend',cartText(r.basket))
  if(r.proposal){
   if(r.items)pending.insertAdjacentHTML('beforeend',choices(r.items))
   propose(pending,r.proposal,r.items,r.quantity)
  }else if(r.items){
   if(!r.compare)previous=(previous+'\n'+text).slice(-1000)
   ticket++;filters={};suggestions=r.items
   $('#search input').value='';$('#more').innerHTML=''
   $('#summary').innerHTML='<small>Assistant results · '+r.items.length+'</small>'
   $('.grid').innerHTML=r.items.length?'':'Try a broader search.'
   $('.scroll').scrollTop=0
   draw(r.items)
   if(r.compare){
    pending.classList.add('wide')
    pending.insertAdjacentHTML('beforeend',comparison(r.items))
   }else if(r.items.length){
    pending.insertAdjacentHTML('beforeend',choices(r.items.slice(0,r.bundle?4:3)))
    if(r.bundle){
     pending.insertAdjacentHTML('beforeend','<p>Bundle total · '+money(r.total)+'</p>')
     propose(pending,'add',r.items)
    }else if(r.items.length>=2){
     const prompt=r.items.length===2?'Compare the first two':'Compare the first three'
     pending.insertAdjacentHTML('beforeend',btn('prompt',prompt,prompt))
    }
   }
   pending.insertAdjacentHTML('beforeend',btn('browse','View catalog','','mobile'))
  }
  pending.scrollIntoView({block:'nearest'})
 }catch(e){pending.textContent=e.message}finally{if($('#chat button'))$('#chat button').disabled=false}
}
function filterDialog(){
 const fields=['brand','color','material','min_price','max_price','min_rating']
 popup('Filter products',form('refine',`<label>Category<select name="category_id"><option value="">All categories</option>${options(filters.category_id)}</select></label>`+
 fields.map((k,i)=>field(k,k.replace('_',' '),i<3?'text':'number',filters[k],i<3?'':'min="0" step="0.01"')).join('')+
 '<label>Sort by<select name="sort"><option value="price">Price ↑</option><option value="price_desc">Price ↓</option><option value="rating">Highest rating</option></select></label>','Apply filters'))
 $('#refine select[name=sort]').value=filters.sort||'price'
}
async function detail(id){
 const session=sessionStorage.token, current=viewed
 const p=await api('/products/'+id)
 if(session!==sessionStorage.token||current!==viewed)return
 viewed.push(p.asin);if(viewed.length>12)viewed.shift()
 popup('Product details',`<div class="stack">${photo(p,'hero')}<h3>${esc(p.name)}</h3><b>${money(p.price_inr)}</b>
 <small>${esc(p.metadata.source_category)} · ${p.metadata.rating?'★ '+p.metadata.rating:'Unrated'}</small>
 ${Object.entries(p.metadata.title_attributes||{}).map(([k,v])=>esc(k.replaceAll('_',' ')+ ' · '+v)).join('<br>')}
 ${btn('add','Add to cart',id,'primary')}</div>`)
}
function count(cart){
 const b=$('nav [data-action=cart]');if(b)b.textContent='Cart ('+cart.items.reduce((s,i)=>s+i.quantity,0)+')'
}
async function cartCount(){count(await api('/cart'))}
async function cart(data){
 data=data||await api('/cart');count(data)
 popup('Your cart',data.items.length?data.items.map(p=>`<div class="row item">${photo(p,'thumb')}<div><div class="title">${esc(p.name)}</div>
 <b>${money(p.subtotal)}</b><div class="row">${btn('qty','−',p.asin+':'+(p.quantity-1))} ${p.quantity} ${btn('qty','+',p.asin+':'+(p.quantity+1))}${btn('delete','Remove',p.asin)}</div></div></div>`).join('')+
 `<div class="stack"><h3>Total · ${money(data.total)}</h3>${btn('pay','Checkout','','primary')}${btn('empty','Clear cart')}</div>`:'<p>Your cart is empty.</p>')
}
async function wallet(){
 const w=await api('/wallet')
 $('nav [data-action=wallet]').textContent='Wallet · '+money(w.balance_inr)
 popup('Demo wallet',`<div class="stack"><h2>${money(w.balance_inr)}</h2><p>One free recharge per sign-in. No real money is involved.</p>${w.recharge_available?btn('recharge','Claim ₹10,000','','primary'):'Reward claimed'}</div>`)
}
async function orders(start=0){
 const list=await api('/orders?offset='+start)
 popup('Your orders','<div class="stack">'+(list.map(o=>btn('order',esc(o.order_id)+' · '+o.status+' · '+money(o.total),o.order_id)).join('')||'No orders yet.')+
 (start?btn('orders','Back',start-24):'')+(list.length===24?btn('orders','Next',start+24):'')+'</div>')
}
async function order(id){
 const o=await api('/orders/'+id)
 popup(id,`<div class="stack"><b>${o.status} · ${money(o.total)}</b>${o.items.map(i=>'<p>'+i.quantity+' × '+esc(i.name)+' · '+money(i.price_inr)+'</p>').join('')}
 ${o.status==='Processing'?'Cancel by '+new Date(o.cancel_until).toLocaleTimeString()+btn('cancel','Cancel order',id):''}${btn('orders','All orders')}</div>`)
}
async function admin(){
 const result=await api('/admin/'+section+'?'+new URLSearchParams({offset,q:query}))
 rows=result.items;modal.close()
 nav.innerHTML=btn('home','Exit admin')
 const cols=Object.keys(rows[0]||{}).filter(k=>k!=='image_url')
 app.innerHTML=`<section class="wrap"><div class="between"><h2>Admin dashboard</h2><div class="tabs">
 ${['products','orders','customers'].map(s=>btn('section',s,s,s===section?'active':'')).join('')}</div></div>
 <div class="box"><form id="find" class="row"><input name="q" maxlength="120" placeholder="Search ${section}" value="${esc(query)}"><button>Search</button></form>
 <table><thead><tr>${cols.map(k=>'<th>'+esc(k.replaceAll('_',' '))+'</th>').join('')}</tr></thead><tbody>
 ${rows.map((r,i)=>'<tr>'+cols.map(k=>'<td>'+esc(r[k])+'</td>').join('')+(section==='products'?'<td>'+btn('edit','Edit',i)+'</td>':'')+'</tr>').join('')}</tbody></table>
 <div class="between item">${offset?btn('page','Previous',offset-25):''}<small>${rows.length?'Page '+(offset/25+1):'No results'}</small>${result.more?btn('page','Next',offset+25):''}</div></div></section>`
}
async function act(a,id){
 switch(a){
 case 'close':return modal.close()
 case 'home':return home()
 case 'login':case 'register':return auth(a==='register')
 case 'logout':await api('/auth/logout','POST');sessionStorage.removeItem('token');return home()
 case 'shop':return shop()
 case 'analytics':return stats.choose()
 case 'source':return stats.open(id)
 case 'metric':return stats.change(id)
 case 'admin':return popup('Administrator sign in',form('adminLogin',field('key','Admin key','password'),'Open dashboard'))
 case 'section':section=id;offset=0;query='';return admin()
 case 'page':offset=Number(id);return admin()
 case 'edit':{
  await getCategories()
  const p=rows[id]
  popup('Edit product',form('edit',field('name','Name','text',p.name)+field('price_inr','Price in INR','number',p.price_inr,'required step="0.01" min="0.01"')+
  '<label>Category<select name="category_id">'+options(p.category_id)+'</select></label>','Save changes'))
  $('#edit').dataset.asin=p.asin;return
 }
 case 'toggle':{
  const hidden=$('.split').classList.toggle('collapsed')
  $('.toggle').textContent=hidden?'Show chat':'Hide chat'
  $('.toggle').setAttribute('aria-expanded',String(!hidden))
  return
 }
 case 'talk':case 'browse':return $('.split').classList.toggle('talk',a==='talk')
 case 'reset':return greeting()
 case 'prompt':return ask(id)
 case 'filters':return filterDialog()
 case 'clear':filters={};return load()
 case 'more':return load(Number(id))
 case 'detail':return detail(id)
 case 'add':count(await api('/cart/'+id,'POST',{quantity:1}));modal.close();return notify('Added to cart')
 case 'cart':return cart()
 case 'empty':return cart(await api('/cart','DELETE'))
 case 'delete':return cart(await api('/cart/'+id,'DELETE'))
 case 'qty':{
  const [asin,n]=id.split(':')
  return cart(await api('/cart/'+asin,+n?'PUT':'DELETE',+n?{quantity:+n}:undefined))
 }
 case 'wallet':return wallet()
 case 'recharge':await api('/wallet/recharge','POST');return wallet()
 case 'orders':return orders(Number(id))
 case 'order':return order(id)
 case 'pay':case 'cancel':{
  const label=id?'Cancel '+id:'Pay '+money((await api('/cart')).total)
  popup(label,form('confirm',field('password','Confirm with your password','password'),id?'Confirm cancellation':'Place order'))
  $('#confirm').dataset.order=id;return
 }
 }
}
async function submit(f){
 const data=Object.fromEntries(new FormData(f))
 switch(f.id){
 case 'login':case 'register':sessionStorage.token=(await api('/auth/'+f.id,'POST',data)).access_token;return shop()
 case 'chat':return ask(data.text)
 case 'refine':filters=Object.fromEntries(Object.entries({...filters,...data}).filter(([,v])=>v!==''));modal.close();return load()
 case 'search':filters.q=data.q;return load()
 case 'analyticsLogin':key=data.key;return stats.open('real')
 case 'adminLogin':key=data.key;section='products';offset=0;query='';return admin()
 case 'find':offset=0;query=data.q;return admin()
 case 'edit':await api('/admin/products/'+f.dataset.asin,'PUT',data);return admin()
 case 'confirm':{
  const id=f.dataset.order
  const o=await api(id?'/orders/'+id+'/cancel':'/orders','POST',data)
  modal.close()
  await Promise.all([order(o.order_id),cartCount(),api('/wallet').then(w=>$('nav [data-action=wallet]').textContent='Wallet · '+money(w.balance_inr))]);return
 }
 }
}
async function run(button,fn){
 button.disabled=true
 try{await fn()}catch(e){notify(e.message)}finally{button.disabled=false}
}
document.addEventListener('click',e=>{
 const b=e.target.closest('[data-action]')
 if(b)run(b,()=>act(b.dataset.action,b.dataset.id))
})
document.addEventListener('submit',e=>{
 e.preventDefault()
 const f=e.target
 if(f.id==='chat')submit(f).catch(e=>notify(e.message))
 else run(f.querySelector('button:not([type=button])'),()=>submit(f))
})
document.addEventListener('error',e=>{if(e.target.tagName==='IMG')e.target.style.visibility='hidden'},true)
modal.addEventListener('close',()=>{if(!modal.open)modal.replaceChildren()})
home()
