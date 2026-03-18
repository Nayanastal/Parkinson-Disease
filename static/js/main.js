/**
 * main.js — Navigation, hero wave, graphs filter, disclaimer modal
 */

// ── Page navigation (now 5 pages) ────────────────────────
const PAGES = ['home','predict','result','graphs','about'];  // result page still exists
const NAV   = {home:'navHome',predict:'navPredict',graphs:'navGraphs',about:'navAbout'};  // result not in nav

function showPage(name) {
  PAGES.forEach(p => {
    document.getElementById('page-'+p).classList.toggle('active', p===name);
    // result has no nav button, skip it
    if (NAV[p]) document.getElementById(NAV[p]).classList.toggle('active', p===name);
  });
  window.scrollTo({top:0,behavior:'smooth'});
  document.getElementById('navLinks').classList.remove('open');

  // When viewing the result page: update the nav pill state
  const pill = document.getElementById('navResultPill');
  if (name === 'result') {
    // Dim the pill dot when result is being viewed (not "new" anymore)
    const dot = document.getElementById('navResultDot');
    if (dot) dot.classList.remove('pulsing');
    if (pill) pill.classList.add('active');
  } else {
    if (pill) pill.classList.remove('active');
  }

  // Show/hide re-analyze FAB — only on result page
  const fab = document.querySelector('.reanalyze-fab');
  if (fab) fab.style.display = name === 'result' ? 'flex' : 'none';
}

// Called from result.js after analysis completes — shows pill then navigates
function goToResult() {
  // Show the contextual result pill with a pulsing dot
  const pill = document.getElementById('navResultPill');
  const dot  = document.getElementById('navResultDot');
  const lbl  = document.getElementById('navResultPillLabel');
  if (pill) pill.style.display = 'flex';
  if (dot)  dot.classList.add('pulsing');
  if (lbl)  lbl.textContent = 'View Result →';
  showPage('result');
}

function toggleMobileNav() { document.getElementById('navLinks').classList.toggle('open'); }

// Stats strip entrance
setTimeout(() => {
  document.querySelectorAll('.stat-cell').forEach((c,i) =>
    setTimeout(() => c.classList.add('lit'), i * 110));
}, 600);

// ── Hero oscilloscope ─────────────────────────────────────
(function(){
  const canvas = document.getElementById('heroWave'); if (!canvas) return;
  const ctx = canvas.getContext('2d'); let t = 0;
  function resize() { canvas.width=canvas.offsetWidth; canvas.height=canvas.offsetHeight||130; }
  resize(); new ResizeObserver(resize).observe(canvas);
  function draw() {
    const W=canvas.width,H=canvas.height; ctx.clearRect(0,0,W,H);
    const g=ctx.createLinearGradient(0,0,W,0);
    g.addColorStop(0,'rgba(11,122,117,0)'); g.addColorStop(0.06,'#0B7A75');
    g.addColorStop(0.94,'#0B7A75'); g.addColorStop(1,'rgba(11,122,117,0)');
    ctx.beginPath(); ctx.strokeStyle=g; ctx.lineWidth=2;
    ctx.shadowColor='#0B7A75'; ctx.shadowBlur=14;
    for(let x=0;x<=W;x++){
      const p=x/W,env=Math.sin(p*Math.PI);
      const y=(Math.sin((p*22+t)*2)*.34+Math.sin((p*11+t*1.3)*2)*.22+Math.sin((p*45+t*.7)*2)*.08)*env;
      x===0?ctx.moveTo(x,H/2+y*H*.42):ctx.lineTo(x,H/2+y*H*.42);
    }
    ctx.stroke(); ctx.shadowBlur=0;
    ctx.strokeStyle='rgba(11,122,117,.25)'; ctx.lineWidth=1; ctx.setLineDash([4,6]);
    const cx=((t*12)%(W*1.4))-W*.2;
    ctx.beginPath(); ctx.moveTo(cx,0); ctx.lineTo(cx,H); ctx.stroke(); ctx.setLineDash([]);
    t+=.018; requestAnimationFrame(draw);
  }
  draw();
})();

// ── Lightbox ──────────────────────────────────────────────
function openLightbox(src) {
  if (!src||src===window.location.href) return;
  document.getElementById('lbImg').src=src;
  document.getElementById('lightbox').classList.add('open');
}
function closeLightbox() { document.getElementById('lightbox').classList.remove('open'); }

// ── Toast ─────────────────────────────────────────────────
function toast(msg, err=false) {
  const el=document.getElementById('toast');
  el.textContent=msg; el.dataset.error=err?'1':'';
  el.classList.add('show'); setTimeout(()=>el.classList.remove('show'), 3400);
}

// ── Disclaimer modal (#9) ─────────────────────────────────
function closeDisclaimer(dontShow) {
  document.getElementById('disclaimerModal').classList.remove('open');
  if (dontShow) sessionStorage.setItem('ns_disc','1');
  document.getElementById('disclaimerBadge').style.display='flex';
}
function reopenDisclaimer() { document.getElementById('disclaimerModal').classList.add('open'); }

// ── Graphs filter + search (#7) ───────────────────────────
const GRAPH_CAT = {
  '01':'eda','02':'eda','03':'smote',
  '04':'features','12':'features',
  '05':'models','06':'models','07':'models','08':'models',
  '09':'models','10':'models','11':'models',
  '13':'shap','14':'shap'
};
let _gFilter='all', _gSearch='';

function filterGraphs(cat) {
  _gFilter=cat;
  document.querySelectorAll('.gf-btn').forEach(b=>b.classList.toggle('active',b.dataset.cat===cat));
  _applyGraphFilter();
}
function searchGraphs(q) { _gSearch=q.toLowerCase(); _applyGraphFilter(); }
function _applyGraphFilter() {
  let vis=0;
  document.querySelectorAll('.g-card').forEach(card=>{
    const key=card.dataset.key||'', title=(card.dataset.title||'').toLowerCase();
    const cat=GRAPH_CAT[key]||'other';
    const show=(_gFilter==='all'||cat===_gFilter)&&(!_gSearch||title.includes(_gSearch)||key.includes(_gSearch));
    card.style.display=show?'':'none'; if(show) vis++;
  });
  const nr=document.getElementById('graphsNoResults');
  if(nr) nr.style.display=vis===0?'':'none';
}

// Keyboard shortcuts
document.addEventListener('keydown', e=>{
  if(e.key==='Escape') closeLightbox();
  if(e.key==='/'&&document.activeElement.tagName!=='INPUT'){
    e.preventDefault(); document.getElementById('graphSearch')?.focus();
  }
});

// ── Init on DOM ready ─────────────────────────────────────
document.addEventListener('DOMContentLoaded', ()=>{
  if (!sessionStorage.getItem('ns_disc')) {
    setTimeout(()=>document.getElementById('disclaimerModal').classList.add('open'), 800);
  } else {
    document.getElementById('disclaimerBadge').style.display='flex';
  }
  // Graphs empty state
  const cards=[...document.querySelectorAll('.g-card')];
  const allMissing=cards.length>0&&cards.every(c=>c.dataset.exists==='false');
  if(allMissing){
    document.getElementById('graphsGrid').style.display='none';
    document.getElementById('graphsEmpty').style.display='';
  }
});
