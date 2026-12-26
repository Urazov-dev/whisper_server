/* Web page logic: language strings, upload / link / .md forms, job list polling, stop / rerun / delete dialogs.
 * Layer: transport (UI event handlers; every action is one fetch to the server API).
 * Main: hdr (API key header), submit, poll (GET /v1/jobs), t (strings ru/en), esc (HTML escaping).
 * Depends on: web/index.html element ids; inlined into WEB_PAGE by app/api.py (tests run it in node with a fake DOM).
 * Easy to break: every value put into HTML goes through esc(); ids must match index.html.
 */

const $=id=>document.getElementById(id);
try{$("key").value=localStorage.getItem("whisperKey")||"";$("mode").value=localStorage.getItem("whisperMode")||""}catch(e){}
$("mode").onchange=()=>{try{localStorage.setItem("whisperMode",$("mode").value)}catch(e){}};
function hdr(){const k=$("key").value.trim();return k?{"Authorization":"Bearer "+k}:{}}
$("stopall").onclick=async()=>{
 $("stopall").disabled=true;
 try{const r=await fetch("/v1/jobs/stop-all",{method:"POST",headers:hdr()});
  if(!r.ok)alert(t("err")+" "+r.status+": "+await r.text())}
 catch(e){alert(t("netErr"))}
 poll();
};
const isMd=f=>/\.md$/i.test(f.name);
function submit(summary){
 const all=Array.from($("files").files), links=$("urls").value.trim();
 const md=all.filter(isMd), media=all.filter(f=>!isMd(f));
 $("up").textContent="";$("ul").textContent="";$("um").textContent="";
 if(!all.length&&!links){$("up").textContent=t("pick");return}
 if(md.length&&!summary){$("up").textContent=t("mdNeedsSum");return}  // .md нечего распознавать
 try{localStorage.setItem("whisperKey",$("key").value.trim())}catch(e){}
 if(links) sendUrls(links,summary);
 // .md — сразу саммари (POST /v1/summary/md), аудио и видео — распознавание; независимо, у каждой своя строка
 if(md.length) postFiles("/v1/summary/md",md,{summary_lang:sumLang()},"um");
 if(media.length) upload(media,summary);
}
$("go").onclick=()=>submit(false);
$("sum").onclick=()=>submit(true);  // распознать + саммари на языке из списка рядом (auto — как в записи)
// язык саммари: auto / ru / en; пока его не меняли — следует языку страницы
function sumLang(){const v=$("sumlang")?$("sumlang").value:"";return v||"auto"}
function savedSumLang(){try{return localStorage.getItem("whisperSumLang")}catch(e){return null}}
async function sendUrls(links,summary){
 const b={url:links,formats:$("fmt").value};
 if($("lang").value) b.language=$("lang").value;
 if($("hot").value.trim()) b.hotwords=$("hot").value.trim();
 if($("prompt").value.trim()) b.prompt=$("prompt").value.trim();
 if($("mode").value=="batch") b.batched=true;
 if(summary){b.summary=true;b.summary_lang=sumLang()}
 try{
  const r=await fetch("/v1/url/transcribe",{method:"POST",headers:Object.assign({"Content-Type":"application/json"},hdr()),body:JSON.stringify(b)});
  if(r.ok){$("ul").textContent=t("linksOk");$("urls").value=""}
  else $("ul").textContent=t("err")+" "+r.status+": "+await r.text();
 }catch(e){$("ul").textContent=t("netErr")}
 poll();
}
function upload(fs,summary){
 const f={formats:$("fmt").value};
 if($("lang").value) f.language=$("lang").value;
 if($("hot").value.trim()) f.hotwords=$("hot").value.trim();
 if($("prompt").value.trim()) f.prompt=$("prompt").value.trim();
 if($("mode").value=="batch") f.batched="true";
 if(summary){f.summary="true";f.summary_lang=sumLang()}
 postFiles("/v1/upload",fs,f);
}
// загрузка файлов с прогрессом: url, файлы, поля формы, out — id строки состояния (по умолчанию "up")
function postFiles(url,fs,fields,out){
 const st=$(out||"up"), busy=b=>{$("go").disabled=$("sum").disabled=b};
 const fd=new FormData(); for(const f of fs) fd.append("files",f);
 for(const [k,v] of Object.entries(fields||{})) fd.append(k,v);
 const x=new XMLHttpRequest(); x.open("POST",url);
 for(const [k,v] of Object.entries(hdr())) x.setRequestHeader(k,v);
 x.upload.onprogress=e=>{if(e.lengthComputable)st.textContent=t("uploading")+": "+Math.round(e.loaded/e.total*100)+"%"};
 x.onload=()=>{busy(false);st.textContent=x.status==200?t("uploaded"):t("err")+" "+x.status+": "+x.responseText;
  $("files").value="";poll()};  // выбор очищается: повторный клик не отправит те же файлы
 x.onerror=()=>{busy(false);st.textContent=t("netErr")};
 busy(true); x.send(fd);
}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
function dec(u){try{return decodeURI(u)}catch(e){return u}}  // %D0%97... -> читаемая кириллица
// ✕: окно подтверждения — удалить вместе с файлами результатов / только из списка / отмена
function delJob(id,running){
 const d=$("deldlg");
 $("delq").textContent=running?t("delQRun"):t("delQ");
 d.dataset.id=id;d.showModal();
}
async function delDo(files){
 const d=$("deldlg"),id=d.dataset.id;d.close();
 if(files===null||!id)return;
 const r=await fetch("/v1/jobs/"+id+(files?"?files=true":""),{method:"DELETE",headers:hdr()});
 if(!r.ok&&r.status!=404)alert(t("err")+" "+r.status+": "+await r.text());
 poll();
}
// ■ остановить (модель выгружается из видеопамяти), ▶ запустить снова (ссылка с папкой — со следующего файла)
async function jobAct(id,act){
 const r=await fetch("/v1/jobs/"+id+"/"+act,{method:"POST",headers:hdr()});
 if(!r.ok&&r.status!=404)alert(t("err")+" "+r.status+": "+await r.text());
 poll();
}
// микро-статус в заголовке: зелёная точка, пока идёт работа; для ссылки с папкой — номер файла N/всего
const TITLE=document.title;
// ---- язык страницы (по умолчанию английский): словарь + перерисовка подписей, без второй версии страницы
const I18N={
 en:{h1:"Whisper — speech to text",files:"Files (audio or video, several allowed; a ready .md — for Summary only)",mdNeedsSum:".md files are not transcribed: press “Summary” to summarize them",
  links:"…or links, one per line: YouTube and other video sites, playlists, Google Drive, Yandex Disk (file or folder)",
  linksNote:"Linked video is not stored on the server — audio is streamed straight into recognition. A folder or playlist → one zip with the same folder structure.",
  lang:"Language",langAuto:"auto (ru/en/he)",langMulti:"mixed languages",langRu:"Russian",langEn:"English",langHe:"Hebrew",
  formats:"Formats",fmtAll:"all",mode:"Mode",modeSeq:"sequential — more accurate",modeBatch:"batched — 3–4× faster",
  modeTip:"Sequential: each chunk uses the previous text — steadier punctuation and terms. Batched: the GPU processes many chunks at once — 3–4× faster, chunks are independent.",
  hot:"Terms (hotwords), comma-separated — optional",more:"More",prompt:"Context hint (prompt)",promptPh:"A talk about AI agents.",
  key:"API key (if set on the server; remembered in this browser)",go:"Transcribe",sum:"Summary",
  sumTip:"Transcribe and make a thesis-style summary with the local model (in the language chosen next to it); a selected .md is summarized as is",
  sumAuto:"as recorded",sumLangTip:"Summary language: as recorded, Russian or English — whatever the language of the transcript",
  stopAll:"■ Stop all",stopAllTip:"Stop the running job and all queued jobs, unload the models from GPU memory. Each job can be run again later (▶)",
  jobs:"Jobs",jobsNote:"(updates itself; you can close the page and come back)",
  err:"Error",netErr:"Network error",pick:"Choose files or paste links",linksOk:"Links accepted, jobs queued",
  uploading:"Uploading",uploaded:"Uploaded, jobs queued",delRunning:"The job is running — stop it first (■)",
  delQ:"Delete this job?",delQRun:"The job is running: it will be stopped in any case, then removed.",
  delFiles:"Delete with result files",delList:"Remove from list only",delCancel:"Cancel",
  idle:"Queue is empty",waiting:"Jobs are waiting in the queue",inQueue:"in queue",recognizing:"transcribing",
  noConn:"no connection",noConnTip:"Server does not respond — will retry in 4 s",badResp:"bad response",badRespTip:"Server replied with non-JSON (proxy?)",
  noAccess:"no access",errLow:"error",srvReplied:"Server replied",needKey:" — API key needed (More → API key)",needKeyQ:" — API key needed?",
  files_n:"files",errsN:", errors: ",errsZip:" (list in zip)",doneFiles:", files done ",of:" of ",
  done:"done",error:"error",stoppedAt:"stopped at ",running:"running ",queued:"queued",min:"min",
  batched:" · batched",resumed:" · resumed after restart",rerun:" · run again",withSum:" · with summary",
  sumErr:"summary failed: ",
  stopTip:"Stop and unload the model from GPU memory (can be run again later)",stopQTip:"Stop (will not run until you press ▶)",
  againFolder:"Run again: continues from the next unfinished file",again:"Run again",
  againDone:"Run again from scratch (previous files stay on disk)",
  unqueue:"Remove from queue",remove:"Delete…",empty:"nothing yet",summaryLink:"summary"},
 ru:{h1:"Whisper — распознавание речи",files:"Файлы (аудио или видео, можно несколько; готовый .md — только для «Саммари»)",mdNeedsSum:"Файлы .md не распознаются: нажмите «Саммари», чтобы сделать по ним саммари",
  links:"…или ссылки, по одной в строке: YouTube и другие видеосайты, плейлист, Google Диск, Яндекс Диск (файл или папка)",
  linksNote:"Видео по ссылке не сохраняется на сервере — звук идёт потоком прямо в распознавание. Папка или плейлист → один zip, внутри та же структура папок.",
  lang:"Язык",langAuto:"авто (ru/en/he)",langMulti:"смешанные языки",langRu:"русский",langEn:"английский",langHe:"иврит",
  formats:"Форматы",fmtAll:"все",mode:"Режим",modeSeq:"пофайлово — точнее",modeBatch:"пакетно — в 3–4 раза быстрее",
  modeTip:"Пофайлово: каждый кусок распознаётся с учётом предыдущего текста — ровнее пунктуация и термины. Пакетно: видеокарта считает много кусков разом — в 3–4 раза быстрее, куски независимы.",
  hot:"Термины (hotwords), через запятую — необязательно",more:"Ещё",prompt:"Подсказка-контекст (prompt)",promptPh:"Доклад про ИИ-агентов.",
  key:"API-ключ (если задан на сервере; запоминается в этом браузере)",go:"Распознать",sum:"Саммари",
  sumTip:"Распознать и сделать тезисное саммари локальной моделью (на языке, выбранном рядом); выбранный .md — сразу саммари",
  sumAuto:"как в записи",sumLangTip:"Язык саммари: как в записи, русский или английский — независимо от языка расшифровки",
  stopAll:"■ Остановить все",stopAllTip:"Остановить идущую задачу и все задачи в очереди, выгрузить модели из видеопамяти. Каждую потом можно запустить снова (▶)",
  jobs:"Задачи",jobsNote:"(обновляется сама; можно закрыть страницу и вернуться)",
  err:"Ошибка",netErr:"Ошибка сети",pick:"Выберите файлы или вставьте ссылки",linksOk:"Ссылки приняты, задачи в очереди",
  uploading:"Загрузка",uploaded:"Загружено, задачи в очереди",delRunning:"Задача выполняется — сначала остановите её (■)",
  delQ:"Удалить задачу?",delQRun:"Задача выполняется: она будет остановлена в любом случае, затем удалена.",
  delFiles:"Удалить вместе с файлами",delList:"Только убрать из списка",delCancel:"Отмена",
  idle:"Очередь пуста",waiting:"Задачи ждут в очереди",inQueue:"в очереди",recognizing:"распознаю",
  noConn:"нет связи",noConnTip:"Сервер не отвечает — проверю снова через 4 с",badResp:"ошибка ответа",badRespTip:"Сервер ответил не JSON (прокси?)",
  noAccess:"нет доступа",errLow:"ошибка",srvReplied:"Сервер ответил",needKey:" — нужен API-ключ (Ещё → API-ключ)",needKeyQ:" — нужен API-ключ?",
  files_n:"файлов",errsN:", ошибок: ",errsZip:" (список в zip)",doneFiles:", готово файлов ",of:" из ",
  done:"готово",error:"ошибка",stoppedAt:"остановлена на ",running:"идёт ",queued:"в очереди",min:"мин",
  batched:" · пакетно",resumed:" · продолжена после перезапуска",rerun:" · запущена снова",withSum:" · с саммари",
  sumErr:"саммари не сделано: ",
  stopTip:"Остановить и выгрузить модель из видеопамяти (потом можно запустить снова)",stopQTip:"Остановить (не запускать, пока не нажмёте ▶)",
  againFolder:"Запустить снова: продолжит со следующего непройденного файла",again:"Запустить снова",
  againDone:"Перезапустить заново (прежние файлы останутся на диске)",
  unqueue:"Снять из очереди",remove:"Удалить…",empty:"пока пусто",summaryLink:"саммари"}};
// этапы задачи приходят с сервера по-русски — для английской страницы переводим начало строки
const STAGES=[["получаю список файлов по ссылке","getting the file list"],["скачиваю звук:","downloading audio:"],["скачиваю звук недавнего стрима (медленно):","downloading a recent stream (slow):"],
 ["распознаю:","transcribing:"],["делаю саммари:","summarizing:"],["упаковываю zip","packing zip"],["останавливаю…","stopping…"],
 ["ждёт продолжения после перезапуска","waiting to resume after restart"],["расшифровка готова, саммари — после остальных файлов","transcript ready, summary after the other files"],["готовлю саммари пачки","preparing batch summaries"],["нет связи? повтор","no connection? retry"],["через","in"],
 ["YouTube блокирует запросы, cookies не подключены — повтор в","YouTube is blocking requests, no cookies set up — retry at"],
 ["YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново — повтор в","YouTube is blocking requests even with cookies: sign in to YouTube again — retry at"],
 ["YouTube блокирует запросы, cookies не подключены","YouTube is blocking requests, no cookies set up"],
 ["YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново","YouTube is blocking requests even with cookies: sign in to YouTube again"]];
let LANG=(()=>{try{return localStorage.getItem("whisperLang")||"en"}catch(e){return "en"}})();
if(!I18N[LANG])LANG="en";
function t(k){return (I18N[LANG]&&I18N[LANG][k])||I18N.ru[k]||k}
function tStage(s){if(LANG=="ru"||!s)return s;for(const [a,b] of STAGES)if(s.startsWith(a))return b+s.slice(a.length);return s}
function applyLang(){
 document.documentElement&&(document.documentElement.lang=LANG);
 if(!document.querySelectorAll)return;
 for(const el of document.querySelectorAll("[data-i18n]"))el.textContent=t(el.dataset.i18n);
 for(const el of document.querySelectorAll("[data-i18n-title]"))el.title=t(el.dataset.i18nTitle);
 for(const el of document.querySelectorAll("[data-i18n-ph]"))el.placeholder=t(el.dataset.i18nPh);
}
function setLang(l){LANG=I18N[l]?l:"en";try{localStorage.setItem("whisperLang",LANG)}catch(e){};if($("sumlang")&&!savedSumLang())$("sumlang").value=LANG;applyLang();poll()}
function live(all){
 const run=all.find(j=>j.status=="running"), queued=all.filter(j=>j.status=="queued").length;
 let txt="", tip=t("idle");
 if(run){
  const tot=run.items_total||0, seen=(run.items_done||0)+(run.errors||[]).length;
  txt=tot>1?Math.min(seen+1,tot)+"/"+tot:(run.progress||0)+"%";
  tip=(tStage(run.stage)||t("recognizing"))+(run.title?" — "+run.title:"");
 }
 if(queued){txt+=(txt?" · ":"")+"+"+queued+" "+t("inQueue");if(!run)tip=t("waiting")}
 $("live").classList.toggle("off",false);
 $("stopall").disabled=!(run||queued);
 $("live").classList.toggle("on",!!(run||queued)); $("livetxt").textContent=txt; $("live").title=tip;
 document.title=txt?txt.split(" · ")[0]+" · "+TITLE:TITLE;
}
function liveOff(txt,tip){  // сервер недоступен или отказал: не показывать старое «работает»
 $("stopall").disabled=true;  // состояние очереди неизвестно
 $("live").classList.toggle("on",false); $("live").classList.toggle("off",true);
 $("livetxt").textContent=txt; $("live").title=tip; document.title=TITLE;
}
let pollSeq=0;
const PER_PAGE=20, MAX_PAGES=10; let PAGE=1;
function goPage(n){PAGE=n;poll()}
function pageJobs(all){  // идущие, ожидающие (в порядке очереди), остальные; лимит страниц — только для остальных
 const by=s=>all.filter(j=>j.status==s), act=by("running").concat(by("queued").sort((a,b)=>a.created<b.created?-1:a.created>b.created?1:0));
 const list=act.concat(all.filter(j=>j.status!="running"&&j.status!="queued")).slice(0,Math.max(PER_PAGE*MAX_PAGES,act.length));
 const n=Math.max(1,Math.ceil(list.length/PER_PAGE)); PAGE=Math.min(Math.max(1,PAGE),n);
 let h=""; for(let i=1;n>1&&i<=n;i++)h+="<button type=button class='btn btn-sm'"+(i==PAGE?" aria-current=page":"")+" onclick='goPage("+i+")'>"+i+"</button>";
 $("pages").innerHTML=h;
 return list.slice((PAGE-1)*PER_PAGE,PAGE*PER_PAGE)}
async function poll(){
 const seq=++pollSeq, ac=new AbortController(), tm=setTimeout(()=>ac.abort(),8000);  // обрыв Wi-Fi/VPN: не ждать минуты TCP-таймаута
 let r,all;
 try{r=await fetch("/v1/jobs",{headers:hdr(),signal:ac.signal})}
 catch(e){if(seq==pollSeq)liveOff(t("noConn"),t("noConnTip"));return}
 finally{clearTimeout(tm)}
 if(r.ok){try{all=await r.json()}catch(e){if(seq==pollSeq)liveOff(t("badResp"),t("badRespTip"));return}}
 if(seq!=pollSeq)return;  // пришёл ответ на устаревший запрос — свежий уже отрисован или в пути
 try{
  if(!r.ok){$("pages").innerHTML="";liveOff(r.status==401?t("noAccess"):t("errLow")+" "+r.status,t("srvReplied")+" "+r.status+(r.status==401?t("needKey"):""));$("jobs").innerHTML="<tr><td class='alert alert-danger'>"+r.status+t("needKeyQ")+"</td></tr>";return}
  live(all); const js=pageJobs(all); const k=$("key").value.trim(); const q=k?"&key="+encodeURIComponent(k):"";
  $("jobs").innerHTML=js.map(j=>{
   const name=j.kind=="url"?(j.title?esc(j.title)+(j.items_total>1?" <span class=muted>("+j.items_total+" "+t("files_n")+")</span>":""):"")+"<br><span class=muted>"+esc(dec(j.path))+"</span>"
     :esc(j.path.split(/[\\/]/).pop());
   const errs=(j.errors||[]).length?" <span class=err title='"+esc(j.errors.join("\n"))+"'>"+t("errsN")+j.errors.length+t("errsZip")+"</span>":"";
   const part=j.items_total>1?t("doneFiles")+(j.items_done||0)+t("of")+j.items_total:"";
   const serr=j.summary_error?"<br><span class=err>"+t("sumErr")+esc(j.summary_error)+"</span>":"";
   const badge=(kind,text)=>"<span class='badge badge-"+kind+"'>"+esc(text)+"</span>";
   const stage=j.stage?"<br><span class=muted>"+esc(tStage(j.stage))+"</span>":"", bar="<div class=bar aria-hidden=true><i style='width:"+j.progress+"%'></i></div>";
   const st=j.status=="done"?badge("success",t("done"))+errs+serr:
     j.status=="error"?badge("danger",t("error"))+"<br><span class=err>"+esc(tStage(j.error))+"</span>":
     j.status=="stopped"?"<span class=badge>"+t("stoppedAt")+(j.progress||0)+"%</span><span class=muted>"+part+"</span>":
     j.status=="running"?badge("info",t("running")+j.progress+"%")+stage+bar:
     badge("warning",t("queued"))+(j.retry_at||j.summary_deferred?stage:"")+bar;
   const sm=j.summary_outputs||[], ext=o=>o.split(".").pop();
   const links=j.status=="done"?j.outputs.filter(o=>!sm.includes(o)).map(o=>"<a href='/v1/jobs/"+j.id+"/result?fmt="+ext(o)+q+"'>"+ext(o)+"</a>").join("")
     +sm.map(o=>"<a href='/v1/jobs/"+j.id+"/result?summary=1&fmt="+ext(o)+q+"'>"+t("summaryLink")+"."+ext(o)+"</a>").join(""):"";
   const info=j.status=="done"&&j.kind!="md"?" <span class=muted>"+esc(j.language||"")+", "+Math.round((j.duration||0)/60)+" "+t("min")+"</span>":"";
   const tags=(j.batched?t("batched"):"")+(j.summary?t("withSum"):"")+(j.resumed?t("resumed"):"")+(j.reruns?t("rerun"):"");
   const id=esc(j.id), btn=(tip,ic,on)=>"<button type=button class='btn btn-sm x' title='"+tip+"' onclick=\""+on+"\">"+ic+"</button>";
   const stop=(j.status=="running"||j.status=="queued")?btn(j.status=="running"?t("stopTip"):t("stopQTip"),"■","jobAct('"+id+"','stop')"):"";
   const again=j.status=="done"?btn(t("againDone"),"↻","jobAct('"+id+"','rerun')"):(j.status=="stopped"||j.status=="error"||(j.status=="queued"&&j.retry_at))?btn(j.kind=="url"&&j.items_total>1?t("againFolder"):t("again"),"▶","jobAct('"+id+"','rerun')"):"";
   const x=stop+again+btn(j.status=="queued"?t("unqueue"):t("remove"),"✕","delJob('"+id+"',"+(j.status=="running")+")");
   return "<tr><td>"+name+info+(tags?" <span class=muted>"+tags+"</span>":"")+"<br>"+links+"</td><td class=st>"+st+"</td><td class=x>"+x+"</td></tr>"}).join("")||"<tr><td class=empty>"+t("empty")+"</td></tr>";
 }catch(e){console.error(e)}  // ошибка отрисовки — не «нет связи»
}
if($("uilang")){$("uilang").value=LANG;$("uilang").onchange=()=>setLang($("uilang").value)}
if($("sumlang")){$("sumlang").value=savedSumLang()||LANG;$("sumlang").onchange=()=>{try{localStorage.setItem("whisperSumLang",$("sumlang").value)}catch(e){}}}
applyLang();
poll(); setInterval(poll,4000);
