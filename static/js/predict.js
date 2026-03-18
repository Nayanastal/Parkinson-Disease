/**
 * predict.js — Input, recording, upload, polling, history
 * #1 volume meter  #3 field hints  #4 XHR upload progress
 * #6 history panel  #8 record button morph animation
 */

// ── Feature metadata for inline hints (#3) ────────────────
const FEAT_META = {
  'MDVP:Fo(Hz)':      {unit:'Hz',  hint:'80 – 260'},
  'MDVP:Fhi(Hz)':     {unit:'Hz',  hint:'80 – 600'},
  'MDVP:Flo(Hz)':     {unit:'Hz',  hint:'60 – 260'},
  'MDVP:Jitter(%)':   {unit:'%',   hint:'0 – 2',    tip:'Cycle-to-cycle pitch variation'},
  'MDVP:Jitter(Abs)': {unit:'s',   hint:'0 – 0.0001'},
  'MDVP:RAP':         {unit:'',    hint:'0 – 0.02', tip:'Relative amplitude perturbation'},
  'MDVP:PPQ':         {unit:'',    hint:'0 – 0.02', tip:'5-point pitch perturbation quotient'},
  'Jitter:DDP':       {unit:'',    hint:'0 – 0.06'},
  'MDVP:Shimmer':     {unit:'',    hint:'0 – 0.2',  tip:'Amplitude variation between cycles'},
  'MDVP:Shimmer(dB)': {unit:'dB',  hint:'0 – 2'},
  'Shimmer:APQ3':     {unit:'',    hint:'0 – 0.1'},
  'Shimmer:APQ5':     {unit:'',    hint:'0 – 0.15'},
  'MDVP:APQ':         {unit:'',    hint:'0 – 0.15'},
  'Shimmer:DDA':      {unit:'',    hint:'0 – 0.3'},
  'NHR':              {unit:'',    hint:'0 – 0.3',  tip:'Noise-to-harmonics ratio'},
  'HNR':              {unit:'dB',  hint:'0 – 40',   tip:'Harmonics-to-noise ratio'},
  'RPDE':             {unit:'',    hint:'0 – 1',    tip:'Recurrence period density entropy'},
  'DFA':              {unit:'',    hint:'0.5 – 1',  tip:'Detrended fluctuation analysis exponent'},
  'spread1':          {unit:'',    hint:'-8 – -2'},
  'spread2':          {unit:'',    hint:'0 – 0.5'},
  'D2':               {unit:'',    hint:'1.5 – 4',  tip:'Correlation dimension'},
  'PPE':              {unit:'',    hint:'0 – 0.6',  tip:'Pitch period entropy (higher = disordered)'},
};

// ── Recorder ──────────────────────────────────────────────
const WORKLET_URL = document.querySelector('meta[name="worklet-url"]')?.content || '';
const recorder    = new Recorder(WORKLET_URL);

let uploadFile=null, recBlob=null, recSecs=0, recTimerHandle=null, waveRAF=null, volRAF=null;

// ── Mode tabs ─────────────────────────────────────────────
function setMode(m) {
  ['audio','manual'].forEach(x=>{
    document.getElementById('ms-'+x).classList.toggle('active',x===m);
    document.getElementById(x+'-panel').style.display=x===m?'':'none';
  });
  resetResult();
}

// ══════════════════════════════════════════════════════════
//  RECORDING  (#1 volume meter, #8 button morph)
// ══════════════════════════════════════════════════════════
async function toggleRecord() {
  const btn=document.getElementById('recBtn');
  if(btn.dataset.state==='recording') await _stopRec();
  else await _startRec();
}

async function _startRec() {
  let stream;
  try { stream=await navigator.mediaDevices.getUserMedia({audio:true,video:false}); }
  catch(e){ toast('Microphone denied — '+e.message, true); return; }

  recSecs=0; recBlob=null;
  document.getElementById('recAudioWrap').style.display='none';
  document.getElementById('extFeats').classList.remove('show');
  _setRecState('recording');
  document.getElementById('recStatus').textContent='Recording… say a sustained "Ahhh"';

  const analyser=await recorder.start(stream);
  _drawWave(analyser);
  _startVolMeter();

  // Start with Analyze disabled until 3s minimum reached (#5)
  _setAudioBtnReady(false);

  recTimerHandle=setInterval(()=>{
    recSecs++;
    const m=String(Math.floor(recSecs/60)).padStart(2,'0');
    const s=String(recSecs%60).padStart(2,'0');
    document.getElementById('recTimer').textContent=`${m}:${s}`;

    // Countdown status until minimum (#5)
    if (recSecs < 3) {
      const left = 3 - recSecs;
      document.getElementById('recStatus').textContent =
        `Recording… ${left}s more for minimum`;
    } else if (recSecs === 3) {
      document.getElementById('recStatus').textContent = '✓ Ready — stop anytime';
    } else if (recSecs >= 10) {
      document.getElementById('recStatus').textContent = '⚠ Ideal length — stop now';
    }
  },1000);
}

async function _stopRec() {
  clearInterval(recTimerHandle);
  cancelAnimationFrame(waveRAF); waveRAF=null;
  cancelAnimationFrame(volRAF);  volRAF=null;

  // Button: morph to checkmark (#8), then back to idle after 1.8s
  _setRecState('success');
  setTimeout(()=>_setRecState('idle'), 1800);

  // Clear volume meter
  _setVolZone(0);
  const c=document.getElementById('recordWave');
  if(c) c.getContext('2d').clearRect(0,0,c.width,c.height);

  recBlob=await recorder.stop();

  // Bug fix: create URL then call .load() to force the browser to
  // buffer the blob before the AudioContext teardown can affect it
  const recUrl = URL.createObjectURL(recBlob);
  const recAudioEl = document.getElementById('recAudio');
  recAudioEl.src = recUrl;
  recAudioEl.load();

  document.getElementById('recAudioWrap').style.display='';
  const method = recorder.method==='worklet' ? 'AudioWorklet' : 'ScriptProcessor';
  document.getElementById('recStatus').textContent = `✓ ${recSecs}s captured · ${method}`;
  document.getElementById('recTimer').textContent  = '—:——';

  // Update player card meta line with duration + file size estimate
  const meta = document.getElementById('recPlaybackMeta');
  if (meta) {
    const kb = recBlob ? (recBlob.size/1024).toFixed(0) : '?';
    const m  = String(Math.floor(recSecs/60)).padStart(2,'0');
    const s  = String(recSecs % 60).padStart(2,'0');
    meta.textContent = `${m}:${s}  ·  ${kb} KB  ·  ${method}`;
  }

  uploadFile = null;
  _setAudioBtnReady(recSecs >= 3);
}

// #8 — button state machine with CSS-driven morph
function _setRecState(state) {
  const btn=document.getElementById('recBtn');
  if(!btn) return;
  btn.dataset.state=state;
  btn.className='rec-btn rec-btn--'+state;
  const icon={idle:'🎤',recording:'⏹',success:'✓'}[state]||'🎤';
  const inner=btn.querySelector('.rec-btn-icon');
  if(inner) inner.textContent=icon;
}

// #5 — Enable/disable analyze button with message
function _setAudioBtnReady(ready) {
  const btn = document.getElementById('audioBtn');
  if (!btn) return;
  if (ready) {
    btn.disabled = false;
    btn.classList.remove('btn--not-ready');
    btn.title = '';
  } else {
    btn.disabled = true;
    btn.classList.add('btn--not-ready');
    btn.title = 'Record at least 3 seconds first';
  }
}

// ── Live waveform canvas ──────────────────────────────────
function _drawWave(analyser) {
  const canvas=document.getElementById('recordWave');
  if(!canvas||!analyser) return;
  const ctx=canvas.getContext('2d');
  canvas.width=canvas.offsetWidth; canvas.height=60;
  const buf=new Uint8Array(analyser.frequencyBinCount);
  function frame(){
    if(!analyser) return;
    waveRAF=requestAnimationFrame(frame);
    analyser.getByteTimeDomainData(buf);
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.strokeStyle='#0B7A75'; ctx.lineWidth=1.8;
    ctx.shadowColor='#0B7A75'; ctx.shadowBlur=4;
    ctx.beginPath();
    const sw=canvas.width/buf.length; let x=0;
    for(let i=0;i<buf.length;i++){
      const v=buf[i]/128;
      i===0?ctx.moveTo(x,v*canvas.height/2):ctx.lineTo(x,v*canvas.height/2); x+=sw;
    }
    ctx.lineTo(canvas.width,canvas.height/2); ctx.stroke(); ctx.shadowBlur=0;
  }
  frame();
}

// ══════════════════════════════════════════════════════════
//  VOLUME METER (#1) — zones: too quiet / good / strong / clipping
// ══════════════════════════════════════════════════════════
const VOL_ZONES=[
  {max:0.02, label:'🔇 Too quiet — speak louder', cls:'quiet'},
  {max:0.25, label:'🎙 Good level',                cls:'good'},
  {max:0.70, label:'✓ Strong signal',              cls:'strong'},
  {max:1.00, label:'⚠ Clipping — move mic back', cls:'clip'},
];

function _startVolMeter(){
  const fill=document.getElementById('volFill');
  const lbl =document.getElementById('volZoneLabel');
  const peak=document.getElementById('volPeak');
  if(!fill) return;
  let peakPct=0;
  function tick(){
    volRAF=requestAnimationFrame(tick);
    const rms=recorder.getRMS();
    const pct=Math.min(rms*350,100);
    peakPct=Math.max(peakPct*0.96, pct);
    fill.style.width=pct+'%';
    if(peak) peak.style.left=Math.min(peakPct,97)+'%';
    _setVolZone(rms, lbl);
  }
  tick();
}

function _setVolZone(rms, lbl) {
  const zone=VOL_ZONES.find(z=>rms<=z.max)||VOL_ZONES[VOL_ZONES.length-1];
  const meter=document.getElementById('volMeter');
  if(meter){ meter.className='vol-meter vol-'+zone.cls; }
  if(lbl)   lbl.textContent=rms>0?zone.label:'';
}

// ══════════════════════════════════════════════════════════
//  FILE UPLOAD (#4) — XHR with progress bar + size warning
// ══════════════════════════════════════════════════════════
function onFileSelect(e){ const f=e.target.files[0]; if(f) _setFile(f); }

function _setFile(f){
  if(f.size>15*1024*1024) toast(`⚠ ${(f.size/1e6).toFixed(1)} MB — large file may take a while`);
  uploadFile=f; recBlob=null;
  document.getElementById('recAudioWrap').style.display='none';
  document.getElementById('uploadAudio').src=URL.createObjectURL(f);
  document.getElementById('audioFname').textContent=f.name;
  document.getElementById('audioFsize').textContent=`${(f.size/1024).toFixed(0)} KB`;
  document.getElementById('audioPreview').classList.add('show');
  _setAudioBtnReady(true);
  toast('📁 '+f.name);
}

function clearAudio(){
  uploadFile=null; recBlob=null;
  document.getElementById('audioPreview').classList.remove('show');
  document.getElementById('audioFileInput').value='';
  document.getElementById('recAudioWrap').style.display='none';
  document.getElementById('extFeats').classList.remove('show');
  _hideUploadProg();
  _setAudioBtnReady(false);
  resetResult();
}

function _showUploadProg(pct){
  const w=document.getElementById('uploadProgress');
  if(!w) return; w.style.display='';
  document.getElementById('uploadProgFill').style.width=pct+'%';
  document.getElementById('uploadProgTxt').textContent=pct<100?`Uploading… ${pct}%`:'Processing audio…';
}
function _hideUploadProg(){
  const w=document.getElementById('uploadProgress'); if(w) w.style.display='none';
}

// Drag & drop
const dz=document.getElementById('uploadDrop');
if(dz){
  dz.addEventListener('dragover', e=>{e.preventDefault();dz.classList.add('drag');});
  dz.addEventListener('dragleave', ()=>dz.classList.remove('drag'));
  dz.addEventListener('drop', e=>{e.preventDefault();dz.classList.remove('drag');const f=e.dataTransfer.files[0];if(f)_setFile(f);});
}

// ── Extracted features ────────────────────────────────────
function showExtFeats(feats){
  const grid=document.getElementById('extFeatsGrid'); grid.innerHTML='';
  Object.entries(feats).forEach(([k,v])=>{
    const meta=FEAT_META[k]||{};
    const div=document.createElement('div'); div.className='ef-item';
    if(meta.tip) div.title=meta.tip;
    div.innerHTML=`<span class="ef-k">${k}${meta.unit?`<em class="ef-unit">${meta.unit}</em>`:''}</span><span class="ef-v">${typeof v==='number'?v.toFixed(5):v}</span>`;
    grid.appendChild(div);
  });
  document.getElementById('extFeats').classList.add('show');
}

// ══════════════════════════════════════════════════════════
//  ANALYZE AUDIO — XHR with upload progress (#4)
// ══════════════════════════════════════════════════════════
async function analyzeAudio(){
  const blob=uploadFile||recBlob;
  if(!blob){ toast('Record or upload audio first', true); return; }
  const btn=document.getElementById('audioBtn'); btn.disabled=true;
  _setAnalyzeBtn('audioBtn', 'loading', 'Uploading…');
  showLoading('Uploading audio…');

  const fd=new FormData();
  fd.append('audio', blob, uploadFile?uploadFile.name:'recording.wav');

  const xhr=new XMLHttpRequest(); xhr.open('POST','/predict_audio');

  xhr.upload.onprogress=e=>{
    if(e.lengthComputable){
      const pct=Math.round(e.loaded/e.total*100);
      _showUploadProg(pct);
      showLoading(pct<100?`Uploading… ${pct}%`:'Decoding audio…');
    }
  };

  xhr.onload=()=>{
    _hideUploadProg();
    try {
      const json=JSON.parse(xhr.responseText);
      if(json.error){ toast('⚠ '+json.error,true); hideLoading(); btn.disabled=false; return; }
      // Features & warnings now arrive via job poll (extraction is async)
      pollJob(json.job_id,'audio');
    } catch(e){ toast('Parse error: '+e.message,true); hideLoading(); btn.disabled=false; }
  };
  xhr.onerror=()=>{ _hideUploadProg(); toast('Network error',true); hideLoading(); _setAnalyzeBtn('audioBtn','idle'); btn.disabled=false; };
  xhr.send(fd);
}

// ── Manual form ───────────────────────────────────────────
async function submitManual(e){
  e.preventDefault();
  const btn=document.getElementById('manualBtn'); btn.disabled=true;
  _setAnalyzeBtn('manualBtn', 'loading', 'Analyzing…');
  showLoading('Running inference…');
  const data={};
  document.querySelectorAll('#featGrid input').forEach(i=>{ data[i.name]=parseFloat(i.value)||0; });
  try{
    const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const json=await res.json();
    if(json.error){ toast('⚠ '+json.error,true); hideLoading(); btn.disabled=false; return; }
    pollJob(json.job_id,'manual');
  } catch(e){ toast('Network error',true); hideLoading(); }
  btn.disabled=false;
}

function fillDemo(profile){
  const d=DEMO[profile]; if(!d) return;
  document.querySelectorAll('#featGrid input').forEach(i=>{ if(d[i.name]!==undefined) i.value=d[i.name]; });
  toast(profile==='healthy'?'✓ Healthy demo loaded':"⬡ Parkinson's demo loaded");
}
function clearForm(){
  document.querySelectorAll('#featGrid input').forEach(i=>(i.value=''));
  resetResult(); toast('Form cleared');
}

// ── Async polling (#2 overlay, #3 button spinner) ─────────
const LOADING_STAGES=[
  [0,    'Uploading audio…'],
  [800,  'Extracting 22 biomarkers…'],
  [4000, 'Running model inference…'],
  [6000, 'Computing SHAP explanations…'],
  [10000,'Finalising result…'],
];

// Show a full-page overlay on the predict page during async wait (#2)
function _showPredictOverlay(msg) {
  let ov = document.getElementById('predictOverlay');
  if (!ov) {
    ov = document.createElement('div');
    ov.id = 'predictOverlay';
    ov.className = 'predict-overlay';
    ov.innerHTML = `
      <div class="predict-overlay-box">
        <div class="predict-overlay-ring"></div>
        <div class="predict-overlay-msg" id="predictOverlayMsg"></div>
        <div class="predict-overlay-elapsed" id="predictOverlayElapsed"></div>
      </div>`;
    document.body.appendChild(ov);
  }
  document.getElementById('predictOverlayMsg').textContent = msg;
  ov.classList.add('show');
}
function _hidePredictOverlay() {
  const ov = document.getElementById('predictOverlay');
  if (ov) ov.classList.remove('show');
}
function _updateOverlay(msg, secs) {
  const m = document.getElementById('predictOverlayMsg');
  const e = document.getElementById('predictOverlayElapsed');
  if (m) m.textContent = msg;
  if (e) e.textContent = secs > 0 ? `${secs}s elapsed` : '';
}

// Update analyze button to show inline spinner (#3)
function _setAnalyzeBtn(id, state, msg) {
  const btn = document.getElementById(id);
  if (!btn) return;
  if (state === 'loading') {
    btn.disabled = true;
    btn.dataset.origText = btn.innerHTML;
    btn.innerHTML = `<span class="btn-spinner"></span> ${msg}`;
    btn.classList.add('btn--analyzing');
  } else {
    btn.disabled = false;
    if (btn.dataset.origText) btn.innerHTML = btn.dataset.origText;
    btn.classList.remove('btn--analyzing');
  }
}

function pollJob(jobId, source) {
  const t0 = Date.now(); let stage = 0;
  _showPredictOverlay(LOADING_STAGES[0][1]);

  const si = setInterval(() => {
    const el = Math.floor((Date.now()-t0)/1000);
    for (let i=LOADING_STAGES.length-1; i>=0; i--) {
      if ((Date.now()-t0) >= LOADING_STAGES[i][0] && stage !== i) {
        stage = i;
        _updateOverlay(LOADING_STAGES[i][1], el);
        showLoading(LOADING_STAGES[i][1]);
        break;
      }
    }
    // Update elapsed counter every tick
    const elapsed = document.getElementById('predictOverlayElapsed');
    if (elapsed) elapsed.textContent = `${Math.floor((Date.now()-t0)/1000)}s elapsed`;
  }, 300);

  let featuresShown = false;

  const poll = async () => {
    try {
      const res  = await fetch('/job/'+jobId);
      const json = await res.json();

      // Show extracted features as soon as they're available (inferring stage)
      if (!featuresShown && json.extracted_features) {
        featuresShown = true;
        showExtFeats(json.extracted_features);
        if (json.extraction_warnings?.length) showExtractionWarnings(json.extraction_warnings);
        _updateOverlay('Running model inference…', Math.floor((Date.now()-t0)/1000));
      }

      if (json.status === 'done') {
        clearInterval(si);
        _hidePredictOverlay();
        _setAnalyzeBtn('audioBtn',  'idle');
        _setAnalyzeBtn('manualBtn', 'idle');
        showResult({...json.result, source});
        addHistory(json.result, source);
      } else if (json.status === 'error') {
        clearInterval(si);
        _hidePredictOverlay();
        _setAnalyzeBtn('audioBtn',  'idle');
        _setAnalyzeBtn('manualBtn', 'idle');
        toast('⚠ '+json.error, true);
        hideLoading();
      } else {
        setTimeout(poll, 400);
      }
    } catch(e) {
      clearInterval(si);
      _hidePredictOverlay();
      _setAnalyzeBtn('audioBtn', 'idle');
      toast('Poll error: '+e.message, true);
      hideLoading();
    }
  };
  setTimeout(poll, 300);
}

// ══════════════════════════════════════════════════════════
//  SESSION HISTORY (#6) — last 5 predictions
// ══════════════════════════════════════════════════════════
let _hist=[];

function addHistory(result, source){
  _hist.unshift({
    time:new Date().toLocaleTimeString(), source,
    label:result.label, probability:result.probability,
    confidence:result.confidence, risk:result.risk_level,
    isPos:result.prediction===1, quality:result.data_quality||'good',
  });
  if(_hist.length>5) _hist.pop();
  _renderHistory();
  const hp=document.getElementById('historyPanel');
  if(hp) hp.style.display='';
}

function _renderHistory(){
  const list=document.getElementById('historyList'); if(!list) return;
  list.innerHTML=_hist.map((e,i)=>`
    <div class="hist-item ${e.isPos?'pos':'neg'}">
      <div class="hist-top">
        <span class="hist-icon" aria-label="${e.isPos?'Positive':'Negative'}">${e.isPos?'⚠':'✓'}</span>
        <span class="hist-verdict">${e.isPos?"PD Detected":"Negative"}</span>
        <span class="hist-prob ${e.isPos?'pos':'neg'}">${e.probability}%</span>
      </div>
      <div class="hist-meta">
        <span class="hist-time">${e.time}</span>
        <span class="hist-src">${e.source==='audio'?'🎙':'📋'} ${e.source}</span>
        <span class="hist-risk r-${e.risk}">${e.risk}</span>
        <span class="hist-qual q-${e.quality}">${e.quality}</span>
      </div>
    </div>`).join('');
}

function clearHistory(){
  _hist=[]; _renderHistory();
  const hp=document.getElementById('historyPanel'); if(hp) hp.style.display='none';
}

// ══════════════════════════════════════════════════════════
//  MANUAL FORM GROUPING (#4) — runs once on load
// ══════════════════════════════════════════════════════════
const FEAT_GROUP_ORDER = [
  'Fundamental Frequency',
  'Jitter',
  'Shimmer',
  'Noise Ratios',
  'Nonlinear Dynamics',
];

function buildFeatGroups() {
  const grid = document.getElementById('featGrid');
  if (!grid || typeof FEAT_GROUPS === 'undefined') return;

  // Bucket feat-group divs by group name
  const buckets = {};
  FEAT_GROUP_ORDER.forEach(g => (buckets[g] = []));
  grid.querySelectorAll('.feat-group[data-feat]').forEach(el => {
    const g = FEAT_GROUPS[el.dataset.feat] || 'Other';
    if (!buckets[g]) buckets[g] = [];
    buckets[g].push(el);
  });

  // Clear grid and rebuild with section wrappers
  grid.innerHTML = '';
  FEAT_GROUP_ORDER.forEach(gName => {
    const items = buckets[gName];
    if (!items || !items.length) return;

    const section = document.createElement('div');
    section.className = 'feat-section';
    section.dataset.group = gName;

    const hdr = document.createElement('button');
    hdr.type = 'button';
    hdr.className = 'feat-section-hdr';
    hdr.setAttribute('aria-expanded', 'true');
    hdr.innerHTML = `
      <span class="feat-section-name">${gName}</span>
      <span class="feat-section-count">${items.length} features</span>
      <span class="feat-section-chevron">▾</span>`;
    hdr.onclick = () => toggleFeatSection(section);

    const body = document.createElement('div');
    body.className = 'feat-section-body feat-grid';
    items.forEach(el => body.appendChild(el));

    section.appendChild(hdr);
    section.appendChild(body);
    grid.appendChild(section);
  });
}

function toggleFeatSection(section) {
  const body = section.querySelector('.feat-section-body');
  const hdr  = section.querySelector('.feat-section-hdr');
  const chev = hdr.querySelector('.feat-section-chevron');
  const open = hdr.getAttribute('aria-expanded') === 'true';
  body.style.display = open ? 'none' : '';
  hdr.setAttribute('aria-expanded', String(!open));
  chev.textContent = open ? '▸' : '▾';
  section.classList.toggle('collapsed', open);
}

document.addEventListener('DOMContentLoaded', buildFeatGroups);
