let selected = null, runId = null, lastCount = 0, geminiKey = null;
let token = sessionStorage.getItem('fraudshield_token') || '';
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const money = value => '$' + Number(value || 0).toLocaleString(undefined, {maximumFractionDigits:0});
const observedMoney = value => value == null ? 'Insufficient history' : money(value);
const ratio = value => value == null ? '—' : Number(value).toFixed(1) + '×';
const featureName = {
  amount_log:'Purchase amount', hour_sin:'Time of day', hour_cos:'Time of day',
  prior_10m_count:'Purchases in 10 minutes', prior_1h_count:'Purchases in 1 hour',
  prior_24h_amount:'Prior 24-hour spend', amount_to_prior_mean:'Amount vs own average',
  amount_to_customer_p90:'Amount vs own high spend', amount_to_category_median:'Amount vs own category median',
  minutes_since_last:'Time since previous purchase', card_history_count:'Available card history',
  merchant_seen_before:'Merchant familiarity', category_seen_before:'Category familiarity',
  device_seen_before:'Device familiarity', distance_from_last_km:'Distance from prior purchase',
  customer_hour_familiarity:'Time-of-day familiarity', device_observed:'Device data availability'};
const contributionText = c => (featureName[c.feature] || c.feature) +
  (Number(c.log_odds_contribution) > 0 ? ' raised' : ' lowered') + ' the model signal';
const pct = value => value == null ? '—' : (100 * value).toFixed(1) + '%';
const badge = value => '<span class="badge ' + esc(value) + '">' +
  esc(value === 'decline' ? 'POTENTIAL FRAUD' : value.toUpperCase()) + '</span>';

async function api(path, method='GET', body) {
  const request = () => fetch(path, {method, headers:{'Content-Type':'application/json','X-Demo-Token':token},
    body:body ? JSON.stringify(body) : undefined});
  let response = await request();
  if (response.status === 401) {
    token = prompt('Enter the FraudShield demo token') || '';
    sessionStorage.setItem('fraudshield_token', token);
    response = await request();
  }
  const result = await response.json();
  if (!response.ok) { const error = Error(result.error || 'Request failed'); error.status = response.status; error.result = result; throw error; }
  return result;
}

async function refresh() {
  try {
    const status = await api('/api/status');
    runId = status.run_id;
    $('mode-note').textContent = status.mode === 'sparkov' ?
      'Curated window from the held-out Sparkov file. Prior card history is reconstructed before scoring. Run metrics describe this selected slice, not the full holdout.' :
      status.mode === 'replay' ? 'Deterministic synthetic scenario replay. A synthetic-domain policy requires corroboration; run metrics use simulator truth.' :
      status.mode === 'simulation' ? 'Live synthetic scenario simulation. A clearly marked synthetic-domain policy requires corroboration; run metrics use simulator truth.' :
      'Choose a demonstration mode. All decisions are shadow recommendations.';
    $('metrics-note').textContent = status.mode === 'sparkov' ?
      'Run metrics compare decisions with Sparkov labels in this deliberately selected window. They are not the independent full-period result or bank performance.' :
      'Run metrics compare a synthetic-domain policy with simulator labels. They do not measure Sparkov or bank production performance.';
    $('agent-status').textContent = '● ML scoring runs without Gemini · ' + status.agent.message;
    $('memory-candidates').textContent = status.memory_candidates +
      ' finalized disagreement case(s) available for governed AI review.';
    const experiment = status.offline_experiment;
    $('offline-experiment').innerHTML = experiment ?
      '<h3 class="mini-head">Offline policy sensitivity test</h3><p>Approved proposal #' + esc(experiment.proposal_id) +
      ' · ' + esc(experiment.rows) + ' fresh synthetic events · seed ' + esc(experiment.seed) +
      '. This fixed threshold check does not implement every AI suggestion or authorize a release.</p>' +
      '<div class="signal-row">Incumbent precision / recall <b>' + pct(experiment.incumbent.precision) +
      ' / ' + pct(experiment.incumbent.recall) + '</b></div>' +
      '<div class="signal-row">Candidate precision / recall <b>' + pct(experiment.candidate.precision) +
      ' / ' + pct(experiment.candidate.recall) + '</b></div>' +
      '<p><b>' + (experiment.candidate_meets_simple_screen ? 'Passed simple screen' : 'Failed simple screen') +
      '</b> · active model unchanged · no release allowed.</p>' : '';
    $('propose-memory').disabled = !runId || !status.memory_candidates;
    $('memory-key-entry').hidden = !runId || !!geminiKey || !status.memory_candidates;
    const rows = await api('/api/events' + (runId ? '?run=' + encodeURIComponent(runId) : ''));
    const m = status.summary;
    $('n').textContent = m.transactions;
    $('alerts').textContent = m.alerts;
    $('alert-rate').textContent = pct(m.alert_rate) + ' alert rate';
    $('value').textContent = money(m.flagged_value);
    $('model').textContent = status.model.version;
    $('precision').textContent = pct(m.precision);
    $('recall').textContent = pct(m.recall);
    $('fp').textContent = m.fp;
    $('fn').textContent = m.fn;
    const holdout = status.model.temporal_test, policy = status.policy_validation?.temporal_test;
    $('holdout-metrics').innerHTML = holdout ?
      '<div class="signal-row">XGBoost PR-AUC <b>' + esc(holdout.pr_auc) + '</b></div>' +
      '<div class="signal-row">XGBoost precision / recall <b>' + pct(holdout.precision) +
      ' / ' + pct(holdout.recall) + '</b></div>' +
      (policy ? '<div class="signal-row">Full policy precision / recall <b>' + pct(policy.precision) +
      ' / ' + pct(policy.recall) + '</b></div><div class="signal-row">Full policy false alerts <b>' +
      esc(policy.fp) + '</b></div>' : '') +
      '<p>Later-period Sparkov synthetic test · ' + esc(holdout.rows) + ' transactions. This period was examined during model iteration, so these v2 figures are exploratory.</p>' :
      'No temporal holdout metadata in this model bundle.';
    $('run-status').textContent = status.running ? 'STREAMING' : runId ? 'COMPLETE' : 'IDLE';
    $('live-indicator').textContent = status.running ? '● LIVE · ' + runId : 'Run ' + (runId || 'not started');
    $('events').innerHTML = rows.length ? rows.slice(0,35).map(r => {
      const f = r.features, d = r.decision;
      return '<tr data-id="' + r.id + '"><td><b>' + esc(r.transaction_id) + '</b><br><small>' +
        esc(r.ts.slice(11,19)) + ' UTC</small></td><td><b>' + esc(r.card_id) +
        '</b><br><small>Tokenized card; customer proxy</small></td><td><b>' + money(r.payload.amount) +
        '</b><br><small>' + esc(r.payload.merchant_category || 'unknown') + ' · ' +
        esc(r.payload.merchant) + '</small></td><td>' + esc(observedMoney(f.run_sector_prior_mean_amount)) +
        '<br><small>' + esc(f.run_sector_prior_count || 0) + ' earlier run events</small></td><td>' +
        esc(observedMoney(f.personal_category_prior_mean_amount)) + '<br><small>Own category mean · ' +
        esc(f.personal_category_prior_count || 0) + ' earlier</small></td><td>' +
        esc(f.prior_10m_count) + ' in 10m<br><small>' + (f.card_history_count ? ratio(f.amount_to_customer_p90) : 'No personal baseline') +
        ' personal p90 · ' + esc(f.card_history_count) + ' prior</small></td><td>' +
        esc(d.model_contributions?.length ? contributionText(d.model_contributions[0]) : 'No model driver saved') +
        '</td><td class="risk">' +
        Math.round(d.risk_score*100) + '/100<br>' + badge(d.recommendation) + '</td></tr>';
    }).join('') :
      '<tr><td colspan="8" class="empty">Start the simulation to see decisions arrive.</td></tr>';
    $('cases-list').innerHTML = rows.filter(r => r.decision.recommendation !== 'approve').slice(0,10).map(r =>
      '<div class="case" data-id="' + r.id + '"><div><b>' + esc(r.transaction_id) +
      '</b><small>' + esc(r.card_id) + ' · ' + esc(r.payload.merchant) + ' · ' +
      money(r.payload.amount) + '</small></div><div>' + badge(r.decision.recommendation) +
      ' <b>' + Math.round(r.decision.risk_score*100) + '</b></div></div>').join('') ||
      'No alerts yet. An approved transaction can also be reviewed in the live table.';
    if (rows[0]) {
      const latest = rows[0], d = latest.decision, f = latest.features;
      $('signal-view').innerHTML = '<div class="signal-row">Supervised model <b>' + pct(d.model_probability) +
        '</b></div><div class="signal-row">Anomaly signal <b>' + pct(d.anomaly_signal) +
        '</b></div><div class="signal-row">Graph signal <b>' + pct(d.graph_signal) +
        '</b></div><div class="signal-row">Rules <b>' + esc(d.rules.length) +
        '</b></div><p>These signals combine into a shadow ' + esc(d.recommendation) + ' recommendation.</p>';
      $('behavior-view').innerHTML = '<div class="signal-row">Customer proxy <b>' + esc(latest.card_id) +
        '</b></div><div class="signal-row">Prior card purchases <b>' + esc(f.card_history_count) +
        '</b></div><div class="signal-row">Own category mean <b>' + esc(observedMoney(f.personal_category_prior_mean_amount)) +
        '</b></div><div class="signal-row">Prior run category mean <b>' + esc(observedMoney(f.run_sector_prior_mean_amount)) +
        '</b></div><div class="signal-row">Amount vs own category median <b>' +
        (f.personal_category_prior_count ? ratio(f.amount_to_category_median) : 'No category history') +
        '</b></div><p>Category mean uses only earlier same-category events in this run; the model uses the card\'s own past-only features.</p>';
    }
    if (rows.length > lastCount && rows[0]) {
      const r = rows[0];
      const descriptions = {
        ordinary:['Ordinary spending','A customer-specific purchase in the simulated stream.'],
        card_testing:['Rapid card testing','A burst of low-value attempts from one card.'],
        account_takeover:['Possible account takeover','High value purchase from a new device and distant location.'],
        shared_device_ring:['Shared-device ring','Several cards are linked by a common device.'],
        legitimate_travel:['Legitimate travel','A legitimate trip may resemble an attack and needs context.']};
      const [name,desc] = descriptions[r.scenario] || ['Transaction observed','Open the row for its saved evidence.'];
      $('attack-name').textContent = name;
      $('attack-desc').textContent = desc;
      $('attack-risk').textContent = 'Latest: ' + r.transaction_id + ' · risk ' +
        Math.round(r.decision.risk_score*100) + '/100 · ' + r.decision.recommendation;
      lastCount = rows.length;
    }
  } catch (error) { $('run-status').textContent = 'ERROR: ' + error.message; }
}

function showExplanation(x) {
  $('explanation').innerHTML = '<b>' + esc(x.summary) + '</b>' +
    '<p><b>Why flagged:</b> ' + esc(x.supporting.join(' ')) + '</p>' +
    '<p><b>What argues for caution:</b> ' + esc(x.counterevidence.join(' ')) + '</p>' +
    '<p><b>Uncertainty:</b> ' + esc(x.uncertainty) + '</p>' +
    '<p><b>Next checks:</b> ' + esc(x.next_checks.join('; ')) + '</p>' +
    '<small>AI agent: ' + esc(x.source) + ' / ' + esc(x.model) + ' · ' + esc(x.status) + '</small>';
  $('case-key-entry').hidden = true;
  $('retry-explanation').hidden = true;
}

async function generateCaseReasoning(id, key) {
  if (key) geminiKey = key;
  if (!geminiKey) { $('case-gemini-key').focus(); return; }
  $('case-gemini-key').value = '';
  $('case-gemini-key').parentElement.hidden = true;
  $('explanation').textContent = 'Generating reasoning for this case from saved evidence…';
  $('generate-explanation').disabled = true;
  $('retry-explanation').hidden = true;
  try {
    const x = await api('/api/events/' + id + '/explanation', 'POST', {gemini_key:geminiKey});
    if (selected?.id === Number(id)) showExplanation(x);
  } catch (error) {
    if (selected?.id === Number(id)) {
      const summary = error.result?.evidence_summary;
      $('explanation').innerHTML = summary ?
        '<b>Gemini reasoning unavailable: ' + esc(error.message) + '</b>' +
        '<p><b>Rule-based evidence summary (not AI-generated):</b> ' + esc(summary.summary) + '</p>' +
        '<p><b>Observed signals:</b> ' + esc(summary.supporting.join(' ')) + '</p>' +
        '<p><b>Reasons for caution:</b> ' + esc(summary.counterevidence.join(' ')) + '</p>' +
        '<p><b>Next checks:</b> ' + esc(summary.next_checks.join('; ')) + '</p>' :
        'Explanation unavailable: ' + esc(error.message);
      $('case-key-entry').hidden = false;
      $('retry-explanation').hidden = false;
    }
  } finally {
    $('case-gemini-key').value = '';
    $('generate-explanation').disabled = false;
    refresh();
  }
}

async function openEvent(id, loadAI=true) {
  try {
    const r = await api('/api/events/' + id);
    selected = r;
    const d = r.decision, f = r.features, reviewed = r.feedback.length > 0;
    $('detail-title').textContent = r.transaction_id;
    const cell = (name,value) => '<div class="detail-cell"><small>' + esc(name) + '</small><b>' + value + '</b></div>';
    $('detail').innerHTML = '<div class="detail-grid">' +
      cell('SHADOW RECOMMENDATION',badge(d.recommendation)) +
      cell('RISK SCORE',Math.round(d.risk_score*100)+'/100') +
      cell('CUSTOMER REFERENCE',esc(r.card_id) + '<small>Tokenized card proxy; no bank customer ID in demo</small>') +
      cell('AMOUNT',money(r.payload.amount)) +
      cell('MERCHANT CATEGORY',esc(r.payload.merchant_category || 'unknown')) +
      cell('PRIOR RUN SECTOR MEAN',esc(observedMoney(f.run_sector_prior_mean_amount)) + '<small>' + esc(f.run_sector_prior_count || 0) + ' earlier same-category transactions</small>') +
      cell('OWN CATEGORY MEAN',esc(observedMoney(f.personal_category_prior_mean_amount)) + '<small>' + esc(f.personal_category_prior_count || 0) + ' earlier same-category purchases</small>') +
      cell('OWN OVERALL MEAN',esc(observedMoney(f.personal_prior_mean_amount))) +
      cell('OWN PRIOR P90',esc(observedMoney(f.personal_prior_p90_amount))) +
      cell('PERSONAL P90 RATIO',f.card_history_count ? ratio(f.amount_to_customer_p90) : 'No prior card history') +
      cell('OWN CATEGORY MEDIAN RATIO',f.personal_category_prior_count ? ratio(f.amount_to_category_median) : 'No prior category history') +
      cell('RECENT CUSTOMER HISTORY',esc(f.card_history_count) + ' events') +
      cell('TRANSACTIONS IN 10 MINUTES',esc(f.prior_10m_count)) +
      cell('TRANSACTIONS IN 1 HOUR',esc(f.prior_1h_count)) +
      cell('PRIOR 24 HOUR SPEND',money(f.prior_24h_amount)) +
      cell('TIME SINCE PREVIOUS',f.card_history_count ? Math.round(f.minutes_since_last) + ' min' : 'No prior transaction') +
      cell('SHARED DEVICE CLUSTER',esc(d.graph_cross_cards || 0) + ' other card(s)') +
      cell('CATEGORY SEEN BEFORE',f.category_seen_before ? 'Yes' : 'No') +
      cell('MODEL PROBABILITY',pct(d.model_probability)) +
      cell('ANOMALY SIGNAL',pct(d.anomaly_signal)) +
      cell('EVALUATION TRUTH',reviewed ? (r.label == null ? 'Unavailable' : r.label ? 'Fraud' : 'Legitimate') : 'Hidden until review') +
      cell('DEVICE SIGNAL',f.device_observed ? (f.device_seen_before ? 'Familiar' : 'New') : 'Unavailable') +
      cell('MERCHANT SEEN BEFORE',f.merchant_seen_before ? 'Yes' : 'No') +
      cell('LOCATION GAP',f.card_history_count ? Math.round(f.distance_from_last_km) + ' km' : 'No prior transaction') +
      '</div><h3>Saved decision evidence</h3><p class="fine">' +
      esc(d.rules.join(' · ') || 'No explicit rule triggered') +
      '<br>Top supervised model contributions: ' +
      esc((d.model_contributions || []).map(contributionText).join('; ')) +
      '<br>Model ' + esc(d.model_version) + ' · Policy ' + esc(d.policy_version) + ' · Shadow only</p>';
    $('prior-feedback').innerHTML = r.feedback.map(fb =>
      '<div class="feedback-entry"><b>' + esc(fb.outcome) + '</b> · ' + esc(fb.actor) +
      ' · ' + esc(fb.created_at) + (fb.finalized ? ' · final' : ' · provisional') +
      '<br>' + esc(fb.note) + '</div>').join('');
    if (loadAI) $('feedback-message').textContent = '';
    $('retry-explanation').hidden = true;
    $('case-key-entry').hidden = true;
    $('overlay').classList.remove('hidden');
    if (d.recommendation === 'approve') {
      $('case-key-entry').hidden = true;
      $('explanation').textContent = 'This transaction was approved, so Gemini was not called. Record missed-fraud feedback if your investigation finds fraud.';
      return;
    }
    if (!loadAI) return;
    $('explanation').textContent = 'Checking for saved case reasoning…';
    try {
      const x = await api('/api/events/' + id + '/explanation');
      if (selected?.id !== r.id) return;
      showExplanation(x);
    } catch (error) {
      if (selected?.id !== r.id) return;
    if (error.status === 404) {
        $('explanation').textContent = geminiKey ?
          'No AI reasoning has been generated for this case. Click Generate case reasoning to request it.' :
          'Enter a Gemini key, then click Generate case reasoning. No LLM call has been made.';
        $('case-key-entry').hidden = false;
        $('case-gemini-key').parentElement.hidden = !!geminiKey;
        if (!geminiKey) $('case-gemini-key').focus();
      } else $('explanation').textContent = 'Could not load saved reasoning: ' + error.message;
    }
  } catch (error) { alert(error.message); }
}

async function memory() {
  const proposals = await api('/api/memory/proposals');
  $('memory-list').innerHTML = proposals.map(p =>
    '<div class="memory-item"><b>Proposal #' + p.id + ' · ' + esc(p.status) +
    (p.response.source === 'ollama' ? ' · Historical Ollama record' : '') +
    '</b><p>' + esc(p.response.hypothesis) + '</p><p><b>Candidate:</b> ' +
    esc(p.response.proposed_change) + '</p><p><b>Validation:</b> ' +
    esc(p.response.evaluation_plan) + '</p><p><b>Risks:</b> ' +
    esc(p.response.risks) + '</p><small>AI agent: ' + esc(p.response.source) +
    ' / ' + esc(p.response.model) + ' · ' + esc(p.response.case_count) +
    ' finalized case(s) · feedback IDs ' + esc((p.response.feedback_ids || []).join(', ')) + '</small><br>' +
    (p.status === 'proposed' ? '<button data-review="' + p.id +
    '" data-status="approved_for_offline_test">Approve offline test</button> ' +
    '<button class="quiet" data-review="' + p.id + '" data-status="rejected">Reject</button>' : '') +
    '</div>').join('') || '<p class="fine">No improvement proposals yet.</p>';
}

document.addEventListener('click', event => {
  const review = event.target.closest('[data-review]');
  if (review) {
    api('/api/memory/review','POST',{proposal_id:Number(review.dataset.review),
      status:review.dataset.status,actor:'demo-reviewer'}).then(memory).catch(e => alert(e.message));
    return;
  }
  const row = event.target.closest('[data-id]');
  if (row) openEvent(row.dataset.id);
});
async function startRun(mode, pace) {
  try {
    await api('/api/start','POST',{count:300,pace,mode});
    geminiKey = null;
    $('case-gemini-key').value = '';
    $('memory-gemini-key').value = '';
    $('case-gemini-key').parentElement.hidden = false;
    lastCount = 0;
    refresh();
  } catch(e) { alert(e.message); }
}
$('start').onclick = () => startRun('simulation', .18);
$('replay').onclick = () => startRun('replay', .12);
$('sparkov').onclick = () => startRun('sparkov', .12);
$('stop').onclick = async () => { try { await api('/api/stop','POST'); geminiKey = null; $('case-gemini-key').parentElement.hidden = false; refresh(); } catch(e) { alert(e.message); } };
$('close').onclick = () => $('overlay').classList.add('hidden');
$('retry-explanation').onclick = () => { if (selected) generateCaseReasoning(selected.id); };
$('generate-explanation').onclick = () => {
  if (!selected) return;
  const key = $('case-gemini-key').value.trim();
  if (!key && !geminiKey) { $('case-gemini-key').focus(); return; }
  generateCaseReasoning(selected.id, key || undefined);
};
$('overlay').onclick = event => { if (event.target === $('overlay')) $('overlay').classList.add('hidden'); };
$('save-feedback').onclick = async () => {
  if (!selected) return;
  try {
    await api('/api/feedback','POST',{event_id:selected.id,outcome:$('outcome').value,
      note:$('note').value,actor:'demo-investigator',finalized:$('finalized').checked});
    $('feedback-message').textContent = 'Feedback recorded. Active model unchanged.';
    $('note').value=''; $('finalized').checked=false;
    await openEvent(selected.id, false);
  } catch(e) { $('feedback-message').textContent=e.message; }
};
$('propose-memory').onclick = async () => {
  const key = $('memory-gemini-key').value.trim();
  if (!geminiKey && !key) { $('memory-gemini-key').focus(); return; }
  if (key) geminiKey = key;
  $('memory-gemini-key').value = '';
  $('memory-status').textContent = 'Reviewing finalized disagreements…';
  try {
    const result = await api('/api/memory/propose','POST',{actor:'demo-reviewer',gemini_key:geminiKey});
    $('memory-status').textContent = 'Proposal #' + result.proposal_id + ' saved for review; live model unchanged.';
    await memory();
  } catch(e) { $('memory-status').textContent=e.message; }
};
refresh();
memory().catch(() => {});
setInterval(refresh,900);
window.addEventListener('pagehide', () => { geminiKey = null; });
