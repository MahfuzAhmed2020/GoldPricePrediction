'use strict';
const $=id=>document.getElementById(id), money=n=>new Intl.NumberFormat('en-US',{style:'currency',currency:'USD'}).format(n);
const buttons=['predict','train','download','indicators'];
async function api(path,method='GET'){const r=await fetch('/api/'+path,{method});let j;try{j=await r.json()}catch{throw Error('HTTP '+r.status)}if(!r.ok)throw Error(j.error||'HTTP '+r.status);return j;}
function chart(points){
    const el=$('chart'),from=$('historyFrom'),to=$('historyTo');
    const hasMonths=points.some(p=>p.date.length>=7);
    for(const input of [from,to]){
        input.type=hasMonths?'month':'number';
        input.min=points[0]?.date||'';input.max=points.at(-1)?.date||'';
        if(!input.value||input.value<input.min||input.value>input.max)input.value=input===from?input.min:input.max;
    }
    function draw(){
        el.onpointermove=null;el.onpointerdown=null;el.onkeydown=null;
        el.replaceChildren();
        if(from.value&&to.value&&from.value>to.value){
            $('historyNote').textContent='From must be on or before To.';
            $('chartValue').textContent='Choose a valid date range.';return;
        }
        const visible=points.filter(p=>(!from.value||p.date>=from.value)&&(!to.value||p.date<=to.value));
        $('historyNote').textContent=hasMonths?'Monthly averages in USD per gram. Both selected months are included.':'Annual averages in USD per gram. Both selected years are included.';
        if(!visible.length){$('chartValue').textContent='No historical prices available for this selection.';return;}
        const ns='http://www.w3.org/2000/svg';
        const add=(tag,attrs,text)=>{const a=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>a.setAttribute(k,v));if(text!==undefined)a.textContent=text;el.append(a);return a;};
        const max=Math.max(...visible.map(p=>p.price))*1.12;
        const x=i=>64+i/Math.max(1,visible.length-1)*550,y=p=>240-p/max*190;
        for(let i=0;i<=4;i++){const v=max*i/4;add('line',{x1:64,x2:614,y1:y(v),y2:y(v),stroke:'#dbe2e3'});add('text',{x:58,y:y(v)+4,'text-anchor':'end','font-size':12,fill:'#5a6970'},'$'+v.toFixed(2));}
        add('polyline',{points:visible.map((p,i)=>x(i)+','+y(p.price)).join(' '),fill:'none',stroke:'#0046be','stroke-width':2.4});
        for(const i of [...new Set([0,Math.floor((visible.length-1)/2),visible.length-1])])add('text',{x:x(i),y:260,'text-anchor':i===0?'start':i===visible.length-1?'end':'middle','font-size':12,fill:'#5a6970'},visible[i].date);
        const guide=add('line',{y1:45,y2:240,stroke:'#5a6970','stroke-dasharray':'4 4'});
        const dot=add('circle',{r:5,fill:'#0046be',stroke:'white','stroke-width':2});
        const label=add('text',{x:64,y:24,'font-size':15,fill:'#202b32','font-weight':600});
        let selected=visible.length-1;
        function inspect(i){selected=Math.max(0,Math.min(visible.length-1,i));const p=visible[selected];guide.setAttribute('x1',x(selected));guide.setAttribute('x2',x(selected));dot.setAttribute('cx',x(selected));dot.setAttribute('cy',y(p.price));label.textContent=p.date+' | '+money(p.price)+' / g';$('chartValue').textContent=label.textContent;}
        function pointer(event){const pt=el.createSVGPoint();pt.x=event.clientX;pt.y=event.clientY;const matrix=el.getScreenCTM();if(!matrix)return;const local=pt.matrixTransform(matrix.inverse());inspect(Math.round((local.x-64)/550*(visible.length-1)));}
        el.onpointermove=pointer;el.onpointerdown=pointer;
        el.onkeydown=event=>{let next=selected;switch(event.key){case 'ArrowLeft':next--;break;case 'ArrowRight':next++;break;case 'Home':next=0;break;case 'End':next=visible.length-1;break;default:return;}event.preventDefault();inspect(next);};
        inspect(selected);
    }
    from.oninput=draw;to.oninput=draw;
    $('historyReset').onclick=()=>{from.value=from.min;to.value=to.max;draw();};
    draw();
}
async function refresh(){let [s,h]=await Promise.all([api('status'),api('history')]);$('count').textContent=s.records+' '+s.frequency;$('period').textContent=s.firstObservation+' – '+s.lastObservation;$('best').textContent=s.selectedModel;$('latest').textContent=money(h.at(-1).price)+' / g';$('latestDate').textContent=s.lastObservation;$('source').textContent='Source file: '+s.source;$('year').min=s.firstForecastYear;$('year').max=s.lastForecastYear;let y=Number($('year').value);if(y<s.firstForecastYear||y>s.lastForecastYear)$('year').value=s.firstForecastYear;const select=$('model');select.replaceChildren(new Option('Automatic selection','auto'));s.metrics.forEach(m=>select.add(new Option(m.model,m.model)));const tbody=$('metrics');tbody.replaceChildren();for(let m of s.metrics){let row=tbody.insertRow();if(m.model===s.selectedModel)row.className='selected';[m.model,m.validationMAE,m.validationRMSE,m.testMAE,m.testRMSE].forEach(v=>row.insertCell().textContent=typeof v==='number'?money(v):v);}const w=$('warnings');w.replaceChildren();for(let warning of s.warnings){let li=document.createElement('li');li.textContent=warning;w.append(li);}chart(h);}
async function action(fn){buttons.forEach(b=>$(b).disabled=true);try{await fn()}catch(e){$('message').textContent='Error: '+e.message}finally{buttons.forEach(b=>$(b).disabled=false)}}
$('forecast').addEventListener('submit',e=>{e.preventDefault();action(async()=>{let r=await api('predict?'+new URLSearchParams({year:$('year').value,model:$('model').value}));$('price').textContent=money(r.price)+' / g';$('detail').textContent=`${r.year} · ${r.model} · ${r.forecastMonths?`${r.observedMonths} observed and ${r.forecastMonths} forecast months. `:''}${r.warning}`;$('message').textContent='Prediction complete.'})});
for(let id of ['train','download','indicators'])$(id).addEventListener('click',()=>action(async()=>{$('message').textContent=id==='train'?'Training models…':'Downloading data…';const r=await api(id,'POST');{await refresh();$('price').textContent='—';$('detail').textContent='Models updated. Select a year to predict.'}$('message').textContent=r.message||'Training complete.'}));
action(refresh);
