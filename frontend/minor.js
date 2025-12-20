// Backend base URL
const API_BASE = 'http://127.0.0.1:8000';

// safe JSON parse
async function safeJson(response) {
  const txt = await response.text().catch(() => '');
  try { return JSON.parse(txt); } catch { return txt || {}; }
}

// UI message helper
function showMessage(el, text, ok = true) {
  if (!el) return;

  if (typeof text === 'object' && text !== null) {
    try { text = JSON.stringify(text, null, 2); } catch (e) { text = String(text); }
  } else {
    text = String(text);
  }
  el.textContent = text;
  el.style.color = ok ? '#0a7' : 'crimson';
}

// FLW ID generator
function generateFlwId() {
  const now = Date.now().toString(36).toUpperCase();
  const rnd = Math.random().toString(36).slice(2, 8).toUpperCase();
  return `FLW-${now}-${rnd}`;
}

// copy text to clipboard
async function copyToClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (e) {
    return false;
  }
}

// wire generate button
const generateBtn = document.getElementById('generate_flw_id');
if (generateBtn) {
  generateBtn.addEventListener('click', (e) => {
    e.preventDefault();
    const id = generateFlwId();
    const inp = document.getElementById('flw_id');
    if (inp) inp.value = id;
    generateBtn.textContent = 'Generated';
    setTimeout(() => generateBtn.textContent = 'Generate FLW ID', 1200);
  });
}

// localStorage helpers
function saveUserContext(userId, role, flwId = null, displayName = null) {
  if (userId != null) localStorage.setItem('br_user_id', String(userId));
  if (role) localStorage.setItem('br_role', role);
  if (flwId) localStorage.setItem('br_flw_id', flwId);
  if (displayName) localStorage.setItem('br_display_name', displayName);

  // fill predict inputs
  const pu = document.getElementById('predict_user_id');
  const pr = document.getElementById('predict_role');
  if (pu) pu.value = localStorage.getItem('br_user_id') || '';
  if (pr) pr.value = localStorage.getItem('br_role') || 'end_user';

  // fill login flw
  const loginFlw = document.getElementById('loginFlwId') || document.getElementById('loginFlw');
  if (loginFlw && localStorage.getItem('br_flw_id')) loginFlw.value = localStorage.getItem('br_flw_id');
}

function restoreUserContext() {
  const uid = localStorage.getItem('br_user_id');
  const role = localStorage.getItem('br_role');
  const flw = localStorage.getItem('br_flw_id');
  const name = localStorage.getItem('br_display_name');
  if (uid || role || flw || name) saveUserContext(uid, role, flw, name);
}
restoreUserContext();

// SIGNUP user
const signupUserForm = document.getElementById('signupFormUser');
const signupUserMsg = document.getElementById('signupUserMsg');

signupUserForm?.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!signupUserMsg) return;
  showMessage(signupUserMsg, 'Creating account...', true);

  const fd = new FormData(signupUserForm);
  fd.set('role', 'end_user');

  try {
    const resp = await fetch(API_BASE + '/signup', { method: 'POST', body: fd });
    const data = await safeJson(resp);
    if (!resp.ok) {
      const err = data?.detail || data?.message || (typeof data === 'string' ? data : 'Signup failed');
      showMessage(signupUserMsg, err, false);
      return;
    }
    const userId = data.user_id ?? null;
    const displayName = data.display_name ?? (document.getElementById('user_display_name')?.value || null);
    showMessage(signupUserMsg, `Signup successful. User ID: ${userId}`, true);
    saveUserContext(userId, 'end_user', null, displayName);
    signupUserForm.reset();
  } catch (err) {
    showMessage(signupUserMsg, 'Network error', false);
    console.error(err);
  }
});

// SIGNUP flw
const signupFlwForm = document.getElementById('signupFormFlw');
const signupFlwMsg = document.getElementById('signupFlwMsg');

signupFlwForm?.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!signupFlwMsg) return;
  showMessage(signupFlwMsg, 'Creating FLW account...', true);

  let flwInput = document.getElementById('flw_id');
  if (!flwInput) {
    flwInput = document.createElement('input');
    flwInput.type = 'hidden';
    flwInput.name = 'flw_id';
    flwInput.id = 'flw_id';
    signupFlwForm.appendChild(flwInput);
  }
  if (!flwInput.value) flwInput.value = generateFlwId();

  const fd = new FormData(signupFlwForm);
  fd.set('role', 'flw');
  fd.set('flw_id', flwInput.value);

  try {
    const resp = await fetch(API_BASE + '/signup', { method: 'POST', body: fd });
    const data = await safeJson(resp);
    if (!resp.ok) {
      const err = data?.detail || data?.message || (typeof data === 'string' ? data : 'FLW signup failed');
      showMessage(signupFlwMsg, err, false);
      return;
    }
    const userId = data.user_id ?? null;
    const generatedFlwId = flwInput.value;
    const displayName = data.display_name ?? (document.getElementById('flw_display_name')?.value || null);
    showMessage(signupFlwMsg, `FLW created. Your FLW ID: ${generatedFlwId}`, true);
    saveUserContext(userId, 'flw', generatedFlwId, displayName);

    // copy to clipboard and inform user
    const copied = await copyToClipboard(generatedFlwId);
    if (copied) {
      showMessage(signupFlwMsg, `FLW created. ID copied to clipboard: ${generatedFlwId}`, true);
    }

    // reset fields (preserve flw_id if you want)
    signupFlwForm.querySelectorAll('input[type="text"], input[type="email"], input[type="tel"], input[type="password"]').forEach(i => { if (i.id !== 'flw_id') i.value = ''; });
  } catch (err) {
    showMessage(signupFlwMsg, 'Network error', false);
    console.error(err);
  }
});

// LOGIN user
const loginUserForm = document.getElementById('loginFormUser');
const loginMsgUser = document.getElementById('loginMsgUser');

loginUserForm?.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!loginMsgUser) return;
  showMessage(loginMsgUser, 'Logging in...', true);

  const emailOrPhone = (document.getElementById('loginEmailOrPhone')?.value || '').trim();
  const password = (document.getElementById('loginPasswordUser')?.value || '').trim();
  const fd = new FormData();
  fd.append('email_or_phone', emailOrPhone);
  fd.append('password', password);

  try {
    const resp = await fetch(API_BASE + '/login', { method: 'POST', body: fd });
    const data = await safeJson(resp);
    if (!resp.ok) {
      const err = data?.detail || data?.message || (typeof data === 'string' ? data : 'Login failed');
      showMessage(loginMsgUser, err, false);
      return;
    }
    const userId = data.user_id ?? null;
    const role = data.role ?? 'end_user';
    const displayName = data.display_name ?? null;
    saveUserContext(userId, role, null, displayName);

    // show friendly message with display name (fallback to userId if name missing)
    const nameToShow = displayName ?? `User ID: ${userId}`;
    showMessage(loginMsgUser, `Welcome, ${nameToShow}! (User ID: ${userId})`, true);

    // optionally go to recognition
    showSection('recognition');
  } catch (err) {
    showMessage(loginMsgUser, 'Network error', false);
    console.error(err);
  }
});

// LOGIN flw
const loginFlwForm = document.getElementById('loginFormFlw');
const loginMsgFlw = document.getElementById('loginMsgFlw');

loginFlwForm?.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!loginMsgFlw) return;
  showMessage(loginMsgFlw, 'Logging in as FLW...', true);

  const flwId = (document.getElementById('loginFlwId')?.value || '').trim();
  const password = (document.getElementById('loginPasswordFlw')?.value || '').trim();
  const fd = new FormData();
  fd.append('flw_id', flwId);
  fd.append('password', password);

  try {
    const resp = await fetch(API_BASE + '/login', { method: 'POST', body: fd });
    const data = await safeJson(resp);
    if (!resp.ok) {
      const err = data?.detail || data?.message || (typeof data === 'string' ? data : 'FLW Login failed');
      showMessage(loginMsgFlw, err, false);
      return;
    }
    const userId = data.user_id ?? null;
    const role = data.role ?? 'flw';
    const displayName = data.display_name ?? null;
    saveUserContext(userId, role, flwId, displayName);

    const nameToShow = displayName ?? `User ID: ${userId}`;
    showMessage(loginMsgFlw, `Welcome FLW, ${nameToShow}! (User ID: ${userId})`, true);
    showSection('recognition');
  } catch (err) {
    showMessage(loginMsgFlw, 'Network error', false);
    console.error(err);
  }
});

// PREDICT form
document.getElementById('predictForm')?.addEventListener('submit', async (e) => {
  e.preventDefault();
  const form = e.target;
  const fd = new FormData(form);

  // Remove empty numeric fields so FastAPI won't try to parse empty string as int
  if (!fd.get('user_id') || String(fd.get('user_id')).trim() === "") fd.delete('user_id');
  if (!fd.get('role_at_time') || String(fd.get('role_at_time')).trim() === "") fd.delete('role_at_time');

  const resultEl = document.getElementById('result') || document.getElementById('predictResult');
  try {
    const res = await fetch(`${API_BASE}/predict/`, { method: 'POST', body: fd });
    const data = await safeJson(res);
    if (!res.ok) {
      showMessage(resultEl, data.detail || data.message || data || 'Prediction failed', false);
      return;
    }
    const conf = data.confidence ?? data.confidance ?? null;
    if (data.breed) {
      resultEl.textContent = `Breed: ${data.breed} (confidence: ${conf !== null ? Number(conf).toFixed(2) : 'N/A'})`;
    } else {
      showMessage(resultEl, data);
    }
  } catch (err) {
    showMessage(resultEl, 'Network error', false);
    console.error(err);
  }
});

// Tabs helpers
function showSignup(type) {
  const userForm = document.getElementById('signupFormUser');
  const flwForm = document.getElementById('signupFormFlw');
  const tabUser = document.getElementById('signupTabUser');
  const tabFlw = document.getElementById('signupTabFlw');
  if (type === 'flw') {
    if (userForm) userForm.style.display = 'none';
    if (flwForm) flwForm.style.display = 'block';
    if (tabUser) tabUser.classList.remove('active');
    if (tabFlw) tabFlw.classList.add('active');
  } else {
    if (userForm) userForm.style.display = 'block';
    if (flwForm) flwForm.style.display = 'none';
    if (tabUser) tabUser.classList.add('active');
    if (tabFlw) tabFlw.classList.remove('active');
  }
}

function showLoginType(type) {
  const userLogin = document.getElementById('loginFormUser');
  const flwLogin = document.getElementById('loginFormFlw');
  const btnUser = document.getElementById('loginTypeUser');
  const btnFlw = document.getElementById('loginTypeFlw');
  if (type === 'flw') {
    if (userLogin) userLogin.style.display = 'none';
    if (flwLogin) flwLogin.style.display = 'block';
    if (btnUser) btnUser.classList.remove('active');
    if (btnFlw) btnFlw.classList.add('active');
  } else {
    if (userLogin) userLogin.style.display = 'block';
    if (flwLogin) flwLogin.style.display = 'none';
    if (btnUser) btnUser.classList.add('active');
    if (btnFlw) btnFlw.classList.remove('active');
  }
}

// init
document.addEventListener('DOMContentLoaded', () => {
  // preview wiring
  const imageInput = document.getElementById('imageInput');
  const preview = document.getElementById('preview');
  if (imageInput) {
    imageInput.addEventListener('change', () => {
      const f = imageInput.files[0];
      if (!f) { if (preview) preview.hidden = true; return; }
      if (preview) { preview.src = URL.createObjectURL(f); preview.hidden = false; }
    });
  }

  // prefill predict hidden fields
  const pu = document.getElementById('predict_user_id');
  const pr = document.getElementById('predict_role');
  if (pu && !pu.value) pu.value = localStorage.getItem('br_user_id') || '';
  if (pr && !pr.value) pr.value = localStorage.getItem('br_role') || 'end_user';

  // prefill login FLW
  const loginFlw = document.getElementById('loginFlwId') || document.getElementById('loginFlw');
  if (loginFlw && localStorage.getItem('br_flw_id')) loginFlw.value = localStorage.getItem('br_flw_id');

  // default views
  showSignup('user');
  showLoginType('user');
});
