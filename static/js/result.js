/**
 * result.js — Result rendering
 * #2 mobile bottom drawer  #5 SHAP explainer collapsible
 * #11 colorblind icons+pattern  #12 skeleton loading
 */

// ── Loading / skeleton (#12) ──────────────────────────────
function showLoading(msg) {
  document.getElementById('resultEmpty').style.display='none';
  document.getElementById('resultContent').classList.remove('show');
  const sk=document.getElementById('resultSkeleton');
  const sp=document.getElementById('loadingState');
  if(sk){ sk.style.display=''; if(sp) sp.style.display='none'; }
  else if(sp) sp.classList.add('show');
  const stg=document.getElementById('skeletonStage');
  if(stg&&msg) stg.textContent=msg;
  const lt=document.getElementById('loadingTxt');
  if(lt&&msg) lt.textContent=msg;
}

function hideLoading() {
  const sk=document.getElementById('resultSkeleton');
  const sp=document.getElementById('loadingState');
  if(sk) sk.style.display='none';
  if(sp) sp.classList.remove('show');
}

function resetResult() {
  document.getElementById('resultEmpty').style.display='';
  document.getElementById('resultContent').classList.remove('show');
  hideLoading();
  const w=document.getElementById('warningBanner'); if(w) w.style.display='none';
  closeMobileDrawer();
}

// ── Extraction warnings ───────────────────────────────────
function showExtractionWarnings(warnings) {
  const banner=document.getElementById('warningBanner');
  if(!banner||!warnings?.length) return;
  const crit=warnings.some(w=>w.level==='critical');
  banner.className=`warning-banner ${crit?'critical':'caution'}`;
  const items=warnings.map(w=>`
    <div class="warn-item">
      <span class="warn-badge ${w.level}">${w.level.toUpperCase()}</span>
      <div>
        <div class="warn-msg">${w.message}</div>
        ${w.affected?.length?`<div class="warn-affected">Affected: ${w.affected.slice(0,4).join(', ')}${w.affected.length>4?` +${w.affected.length-4} more`:''}</div>`:''}
      </div>
    </div>`).join('');
  banner.innerHTML=`
    <div class="warn-header"><span class="warn-icon">${crit?'⚠':'⚡'}</span>
    <span class="warn-title">${crit?'Critical: Poor Extraction Quality':'Caution: Some Features Estimated'}</span></div>
    <div class="warn-items">${items}</div>
    <div class="warn-footer">Re-record in a quiet space with a clear, sustained "Ahhh" for best accuracy.</div>`;
  banner.style.display='';
}

// ══════════════════════════════════════════════════════════
//  MAIN RESULT RENDERER
// ══════════════════════════════════════════════════════════
function showResult(d) {
  hideLoading();
  document.getElementById('resultEmpty').style.display='none';
  const isPos=d.prediction===1;

  // Warnings
  if((d.extraction_warnings||[]).length) showExtractionWarnings(d.extraction_warnings);
  else { const b=document.getElementById('warningBanner'); if(b) b.style.display='none'; }

  // Quality badge
  const qb=document.getElementById('dataQualityBadge');
  if(qb){
    const q=d.data_quality||'good';
    const ql={good:'✓ Good Signal',fair:'⚡ Fair Signal',poor:'⚠ Poor Signal'};
    qb.textContent=ql[q]||q; qb.className=`quality-badge quality-${q}`; qb.style.display='';
  }

  // ── Gauge (#11 colorblind: icon + hatch pattern) ─────────
  const fill=document.getElementById('gaugeFill');
  if(fill){
    fill.style.strokeDashoffset=251.3*(1-d.probability/100);
    fill.setAttribute('stroke', isPos?'url(#gaugeGradPos)':'url(#gaugeGradNeg)');
  }
  // Hatch pattern overlay for colorblind users (visible only on positive)
  const hp=document.getElementById('gaugeHatchPath');
  if(hp){ hp.style.display=isPos?'':'none'; }

  // Large icon in gauge centre (#11)
  const gi=document.getElementById('gaugeIcon');
  if(gi){ gi.textContent=isPos?'⚠':'✓'; gi.setAttribute('fill',isPos?'#F43F5E':'#34D399'); }

  const gp=document.getElementById('gaugePct');
  if(gp) animateCounter(gp,0,d.probability,1200,v=>v.toFixed(1)+'%');

  // ── Verdict (#11: icon prefix) ────────────────────────────
  const vEl=document.getElementById('resultVerdict');
  if(vEl){
    vEl.textContent=(isPos?'⚠ ':'✓ ')+d.label;
    vEl.className='result-verdict '+(isPos?'pos':'neg');
    vEl.setAttribute('role','status');
    vEl.setAttribute('aria-live','assertive');
  }

  document.getElementById('resultConf').textContent=`Model confidence: ${d.confidence}%`;

  const st=document.getElementById('srcTag');
  if(st) st.innerHTML=`<span class="src-dot ${d.source==='audio'?'audio':'manual'}"></span>${d.source==='audio'?'🎙 Audio':'📋 Manual'} &nbsp;·&nbsp; ${new Date().toLocaleTimeString()}`;

  const rc=document.getElementById('riskChip');
  if(rc){ rc.textContent=d.risk_level+' Risk'; rc.className='risk-chip '+d.risk_level; }

  const cls=isPos?'pd':'ok';
  animateBar('mProbBar','mProbVal',d.probability,cls);
  animateBar('mConfBar','mConfVal',d.confidence,cls);

  // Concerns
  const cw=document.getElementById('concernsWrap'), cl=document.getElementById('concernsList');
  if(cw&&cl){
    cl.innerHTML='';
    if(d.concerns?.length){
      cw.style.display=''; d.concerns.forEach(c=>{
        const el=document.createElement('div'); el.className='concern-item'; el.textContent=c; cl.appendChild(el);
      });
    } else cw.style.display='none';
  }

  // SHAP (#5)
  const sw=document.getElementById('shapWrap'), si=document.getElementById('shapImg');
  if(sw&&si){
    if(d.shap_image){ si.src='data:image/png;base64,'+d.shap_image; sw.style.display=''; }
    else sw.style.display='none';
  }

  const content=document.getElementById('resultContent');
  content.classList.add('show');

  // Navigate to dedicated Result page with transition toast (#2)
  if(typeof goToResult === 'function') {
    toast('✓ Analysis complete — opening result ↗');
    setTimeout(goToResult, 320);   // brief pause so toast is readable
  } else {
    content.scrollIntoView({behavior:'smooth',block:'start'});
  }

  // Stagger section animations
  setTimeout(() => {
    content.querySelectorAll('.result-section').forEach((sec,i)=>{
      sec.style.animationDelay=`${i*70}ms`; sec.classList.add('slide-in');
    });
  }, 80); // small delay lets the page transition complete first
}

// ══════════════════════════════════════════════════════════
//  MOBILE BOTTOM DRAWER (#2)
// ══════════════════════════════════════════════════════════
function openMobileDrawer(d) {
  const drawer=document.getElementById('mobileDrawer'); if(!drawer) return;
  // Re-render a compact summary into the drawer
  const isPos=d&&d.prediction===1;
  const body=document.getElementById('drawerBody');
  if(body && d){
    body.innerHTML=`
      <div class="drawer-verdict ${isPos?'pos':'neg'}">
        <span class="drawer-icon" aria-hidden="true">${isPos?'⚠':'✓'}</span>
        <div>
          <div class="drawer-label">${(isPos?'⚠ ':'✓ ')+d.label}</div>
          <div class="drawer-prob">${d.probability}% probability · ${d.confidence}% confidence</div>
        </div>
      </div>
      <div class="drawer-bars">
        <div class="drawer-bar-row">
          <span>PD Probability</span><span>${d.probability}%</span>
          <div class="drawer-track"><div class="drawer-fill ${isPos?'pd':'ok'}" style="width:${d.probability}%"></div></div>
        </div>
        <div class="drawer-bar-row">
          <span>Confidence</span><span>${d.confidence}%</span>
          <div class="drawer-track"><div class="drawer-fill ${isPos?'pd':'ok'}" style="width:${d.confidence}%"></div></div>
        </div>
      </div>
      ${d.concerns?.length?`<div class="drawer-concerns"><strong>⚕ Observations</strong>${d.concerns.slice(0,3).map(c=>`<div class="drawer-concern">▸ ${c}</div>`).join('')}</div>`:''}
      <p class="drawer-scroll-hint">↑ Scroll up to view full SHAP explanation</p>
    `;
  }
  drawer.classList.add('open');
  document.body.classList.add('drawer-open');
}

function closeMobileDrawer() {
  const d=document.getElementById('mobileDrawer'); if(d) d.classList.remove('open');
  document.body.classList.remove('drawer-open');
}

// ══════════════════════════════════════════════════════════
//  SHAP PLAIN-LANGUAGE EXPLAINER (#5)
// ══════════════════════════════════════════════════════════
function toggleShapExplainer() {
  const body=document.getElementById('shapExplainerBody');
  const btn =document.getElementById('shapExplainerBtn');
  if(!body||!btn) return;
  const open=body.style.display==='block';
  body.style.display=open?'none':'block';
  btn.textContent=open?'▸ What does this mean?':'▾ Hide explanation';
  btn.setAttribute('aria-expanded', String(!open));
}

// ── Helpers ───────────────────────────────────────────────
function animateCounter(el,from,to,dur,fmt=v=>v){
  const t0=performance.now();
  const tick=now=>{
    const p=Math.min((now-t0)/dur,1);
    el.textContent=fmt(from+(to-from)*(1-Math.pow(1-p,3)));
    if(p<1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function animateBar(barId,valId,pct,cls){
  const bar=document.getElementById(barId), val=document.getElementById(valId);
  if(!bar||!val) return;
  requestAnimationFrame(()=>{ bar.style.width=pct+'%'; bar.className='metric-fill '+cls; });
  val.textContent=pct+'%';
}
