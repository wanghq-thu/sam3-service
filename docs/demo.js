// Recorded SAM 3 responses. Contours are simplified for display only.
const $ = selector => document.querySelector(selector);
const video = $('video'), canvas = $('canvas'), ctx = canvas.getContext('2d');
const { detections, frames, fps, w, h, det_ms } = recording;
const last = frames.length - 1;
const seeds = frames[0].objects.map(o => detections.find(d => d.id === o.id));
const colors = ['#bdff52', '#38e5ff', '#ff9262'];
const palette = ['#26debc','#9e8aff','#ffbb3d','#ff639e','#63deff','#42e2a2','#ad8fff','#ff7265','#ffca54'];
const swatch = obj => {
  const seed = seeds.findIndex(o => o.id === obj.id);
  return seed < 0 ? palette[detections.indexOf(obj) % palette.length] : colors[seed];
};
let tracking = false, frame = 0, split = 30, zh = false, ready = false;
const hidden = new Set();
const t = (en, cn) => zh ? cn : en;
const playIcon = '<svg viewBox="0 0 24 24"><path fill="currentColor" stroke="none" d="M6 3v18l15-9z"/></svg>';
const pauseIcon = '<svg viewBox="0 0 24 24"><path fill="currentColor" stroke="none" d="M5 4h5v16H5zM14 4h5v16h-5z"/></svg>';
const eye = '<svg viewBox="0 0 24 24"><path d="M2 12Q12-4 22 12Q12 28 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
const off = '<svg viewBox="0 0 24 24"><path d="M3 3l18 18M2 12q4 7 11 7m9-7Q18 5 11 5"/></svg>';
$('#scrub').max = last;
canvas.width = w;
canvas.height = h;

function outline(obj) {
  ctx.beginPath();
  for (const path of obj.paths) {
    ctx.moveTo(path[0],path[1]);
    for (let i=2; i<path.length; i+=2) ctx.lineTo(path[i],path[i+1]);
    ctx.closePath();
  }
  const color = swatch(obj);
  ctx.globalAlpha = Number($('#opacity').value) / 100;
  ctx.fillStyle = color;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = color;
  ctx.lineWidth = tracking ? 4 : 2.6;
  ctx.lineJoin = 'round';
  ctx.stroke();
}

function badge(obj) {
  // Anchor the label to the upper end of the visible mask.
  const top = obj.box[1];
  let x = obj.box[0];
  for (const p of obj.paths) {
    for (let i=1; i<p.length; i+=2) if (p[i] <= top + 2) x = p[i-1];
  }
  x = Math.min(w-62,Math.max(62,x));
  const y = Math.max(8,top-63);
  ctx.fillStyle = ctx.strokeStyle = swatch(obj);
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x,top+4);
  ctx.lineTo(x,y+39);
  ctx.stroke();
  ctx.beginPath();
  ctx.roundRect(x-51,y,102,40,8);
  ctx.fill();
  ctx.fillStyle = '#101213';
  ctx.font = 'bold 24px monospace';
  ctx.textAlign = 'center';
  ctx.fillText('ID '+obj.id,x,y+28);
}

function draw() {
  if (!ready || video.readyState < 2 || video.seeking) return;
  const result = frames[frame];
  const objects = tracking ? result.objects : detections;
  const nonempty = objects.filter(o => o.area);
  const visible = nonempty.filter(o => !hidden.has(o.id));
  ctx.drawImage(video,0,0,w,h);
  ctx.save();
  if (!tracking) {
    ctx.beginPath();
    ctx.rect(w*split/100,0,w,h);
    ctx.clip();
  }
  visible.forEach(outline);
  if (tracking) visible.forEach(badge);
  ctx.restore();
  $('#count').innerHTML = nonempty.length + (tracking ? '<small> / '+seeds.length+'</small>' : '');
  $('#timing').textContent = Math.round(tracking ? result.ms : det_ms);
  $('#empty').hidden = !tracking || nonempty.length > 0;
  $('#scrub').value = frame;
  $('#frame').textContent = String(frame).padStart(3,'0')+' / '+last;
  $('.after').textContent = tracking ? t('Tracking','目标跟踪') : t('Masks','实例掩膜');
  for (const [i,button] of Array.from(document.querySelectorAll('.seed')).entries()) {
    const o = objects.find(obj => obj.id === seeds[i].id);
    button.querySelector('span').textContent = tracking ?
      (o.area ? o.area.toLocaleString('en-US')+' px' : t('Empty','空掩膜')) :
      (100*o.score).toFixed(1)+'%';
  }
}

function controls() {
  const stopped = video.paused || video.ended;
  $('#play').innerHTML = stopped ? playIcon : pauseIcon;
  $('#action').innerHTML = !tracking ? playIcon+t('Play tracking','播放跟踪') :
    !stopped ? pauseIcon+t('Pause','暂停') :
    frame === last ? playIcon+t('Replay','重新播放') : playIcon+t('Resume','继续播放');
}

function ui() {
  document.documentElement.lang = zh ? 'zh-CN' : 'en';
  $('#language').textContent = zh ? 'EN' : '中文';
  document.querySelectorAll('[data-en]').forEach(el => el.textContent = t(el.dataset.en,el.dataset.zh));
  for (const key of ['.before','#divider','.detectBar']) $(key).hidden = tracking;
  $('.trackBar').hidden = !tracking;
  $('#detect').setAttribute('aria-pressed',!tracking);
  $('#track').setAttribute('aria-pressed',tracking);
  $('#quantity').textContent = tracking ? t('Nonempty','非空掩膜') : t('Instances','检测实例');
  $('#seedLabel').textContent = tracking ? t('Tracks · mask area','目标 · 掩膜面积') : t('Tracking seeds · score','跟踪初始目标 · 检测分数');
  $('#note').textContent = tracking ?
    t('Recorded at 30 fps. Playback speed is independent of inference time.','原视频为 30 帧/秒。回放速度与实际推理速度相互独立。') :
    t('Recorded inference. Toggle the three seed masks to inspect the selection.','实测回放。点击目标 ID 可单独显示或隐藏对应掩膜。');
  $('#seeds').replaceChildren();
  for (const seed of seeds) {
    const button = document.createElement('button');
    button.className = 'seed';
    button.style.setProperty('--swatch',swatch(seed));
    button.title = t('Show or hide mask','显示或隐藏掩膜');
    button.setAttribute('aria-pressed',!hidden.has(seed.id));
    button.innerHTML = '<i></i>ID '+seed.id+'<span></span>'+(hidden.has(seed.id) ? off : eye);
    button.onclick = () => {
      if (hidden.has(seed.id)) hidden.delete(seed.id);
      else hidden.add(seed.id);
      button.setAttribute('aria-pressed',!hidden.has(seed.id));
      button.querySelector('svg').outerHTML = hidden.has(seed.id) ? off : eye;
      draw();
    };
    $('#seeds').append(button);
  }
  controls();
  draw();
}

function seek(index) {
  video.pause();
  frame = Math.max(0,Math.min(last,index));
  video.currentTime = (frame+0.1)/fps;
  controls();
}
function mode(track) {
  if (tracking === track) return;
  tracking = track;
  seek(0);
  ui();
  compare(split);
}
async function toggle() {
  if (!tracking) mode(true);
  if (!video.paused) return video.pause();
  if (frame === last) seek(0);
  try { await video.play(); } catch (error) {
    if (error.name !== 'AbortError') $('#note').textContent = error.message;
  }
}
function tick(now, metadata) {
  if (!video.paused && !video.seeking && tracking) {
    frame = Math.min(last, Math.round(metadata.mediaTime * fps));
    draw();
  }
  video.requestVideoFrameCallback(tick);
}
video.onloadeddata = () => {
  ready = true;
  $('#loading').hidden = true;
  draw();
};
video.onerror = () => {
  $('#loading').textContent = 'Unable to load books.mp4 · 请使用支持 H.264 的浏览器打开完整演示';
};
video.onseeked = draw;
video.onplay = video.onpause = controls;
video.onended = () => { frame = last; draw(); controls(); };
if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(tick);
else video.ontimeupdate = () => {
  if (tracking && !video.paused) {
    frame = Math.min(last,Math.floor(video.currentTime * fps));
    draw();
  }
};
$('#play').onclick = $('#action').onclick = toggle;
$('#prev').onclick = () => seek(frame-1);
$('#next').onclick = () => seek(frame+1);
$('#scrub').oninput = event => seek(+event.target.value);
$('#speed').onclick = event => {
  video.playbackRate = video.playbackRate === 1 ? 0.25 : video.playbackRate*2;
  event.target.textContent = video.playbackRate+'×';
};
$('#detect').onclick = () => mode(false);
$('#track').onclick = () => mode(true);
$('#opacity').oninput = e => { $('#alpha').value = e.target.value+'%'; draw(); };
const divider = $('#divider');
function compare(percent) {
  split = Math.max(0,Math.min(100,percent));
  divider.setAttribute('aria-valuenow',Math.round(split));
  $('#stage').style.setProperty('--split',split+'%');
  $('.before').hidden = tracking || split < 18;
  $('.after').hidden = !tracking && split > 77;
  draw();
}
function slide(e) {
  const rect = canvas.getBoundingClientRect();
  compare((e.clientX-rect.left)*100/rect.width);
}
divider.onpointerdown = e => { divider.setPointerCapture(e.pointerId); slide(e); };
divider.onpointermove = e => { if (divider.hasPointerCapture(e.pointerId)) slide(e); };
divider.onkeydown = e => {
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    compare(split + (e.key === 'ArrowLeft' ? -2 : 2));
  }
};
$('#language').onclick = () => { zh = !zh; ui(); compare(split); };
$('#sdk').onclick = () => { video.pause(); $('dialog').showModal(); };
$('#close').onclick = () => $('dialog').close();
ui();
compare(split);
if (video.readyState >= 2) video.onloadeddata();
if (video.error) video.onerror();
