"""模型效果演示：点击靶场 + 训练好的残差 TCN 驱动「虚拟光标」画出轨迹。

运行：
    python model_effect_demo.py

页面点「开始」后，模型按虚拟光标当前位置 → 目标靶生成拟人轨迹，
并从真人采集库中挑选一条距离/方向/时长最接近的轨迹做端点对齐后叠加对照；
页面用一个仿 Windows 箭头的虚拟光标沿模型轨迹平滑移动并模拟点击，
实时绘制「模型规划轨迹」「真人对照轨迹」与「虚拟光标实际路径」，直到点击「停止」。

全程不调用 SendInput、不移动真实鼠标、不安装任何全局钩子；
只读取虚拟桌面尺寸做坐标系换算，不采集窗口标题或输入内容。
"""
import argparse
import ctypes
import random
import json
import math
import os
import statistics as st
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import baseline as bl
import train as t

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int

# 页面状态（HTTP 线程共享）
RUNNING = {"value": False}
VIEWPORT = {"dpr": 1.0, "offX": 0.0, "offY": 0.0}
SPEED = {"value": 1.0}
HUMAN_REF = {"peak_velocity_pos": 0.203, "path_ratio": 1.014, "tremor_px": 0.630}
HUMAN_LIBRARY = []
SAMPLER = None
MODEL = None
PARAMS = None
MODEL_SCREEN = None
VIRTUAL = None

PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>鼠标轨迹模型演示靶场</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:100%;height:100%;overflow:hidden;background:#11151c;color:#e6edf3;
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif;user-select:none}
canvas{display:block;width:100%;height:100%;cursor:none}
#hud{position:fixed;top:0;left:0;right:0;height:52px;display:flex;align-items:center;
  justify-content:space-between;padding:0 20px;background:rgba(17,21,28,.9);
  border-bottom:1px solid #262d38;font-size:14px;pointer-events:none}
#stat span{margin-left:18px;color:#8b949e}
#stat b{color:#e6edf3;font-variant-numeric:tabular-nums}
.ctrl{pointer-events:auto;display:flex;align-items:center;gap:10px}
button{background:#1f2937;color:#e6edf3;border:1px solid #374151;border-radius:6px;
  padding:6px 16px;font-size:13px;cursor:pointer}
button:hover:not(:disabled){background:#374151}
button:disabled{opacity:.45;cursor:default}
#startBtn{background:#1d4ed8;border-color:#2563eb}
#startBtn:hover:not(:disabled){background:#2563eb}
#stopBtn{background:#7f1d1d;border-color:#991b1b}
#stopBtn:hover:not(:disabled){background:#991b1b}
#speed{pointer-events:auto;background:#1f2937;color:#e6edf3;border:1px solid #374151;
  border-radius:5px;padding:5px 6px;font-size:13px}
#showHumanWrap{pointer-events:auto;display:flex;align-items:center;gap:5px;
  font-size:12px;color:#c084fc;cursor:pointer}
#showHuman{accent-color:#c084fc;cursor:pointer}
#metrics{position:fixed;top:64px;left:20px;background:rgba(17,21,28,.82);
  border:1px solid #262d38;border-radius:8px;padding:10px 14px;font-size:12px;
  line-height:1.8;color:#8b949e;pointer-events:none;min-width:250px}
#metrics b{color:#e6edf3;font-variant-numeric:tabular-nums}
#metrics .k{color:#58a6ff}
#metrics .g{color:#3fb950}
#metrics .p{color:#c084fc}
#metrics .p b{color:#e879f9}
#metrics .h{color:#f0b429}
#metrics .note{font-size:11px;color:#6e7681;line-height:1.5;margin-top:2px}
#tip{position:fixed;bottom:16px;left:0;right:0;text-align:center;font-size:13px;
  color:#8b949e;pointer-events:none}
#done{position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);display:none;
  background:#1b222d;border:1px solid #303a49;border-radius:12px;padding:24px 34px;
  text-align:center;min-width:280px;box-shadow:0 12px 40px rgba(0,0,0,.5)}
#done h2{font-size:18px;margin-bottom:10px;color:#3fb950}
#done p{font-size:13px;color:#8b949e;line-height:1.9}
#done.error h2{color:#f85149}
</style></head><body>
<div id="hud">
  <div>模型轨迹演示靶场 <span style="color:#8b949e;font-size:12px">· 虚拟光标模式</span></div>
  <div id="stat">
    <span>命中 <b id="hits">0</b></span><span>脱靶 <b id="miss">0</b></span>
    <span>均时 <b id="avg">--</b> ms</span>
  </div>
  <div class="ctrl">
    <label id="showHumanWrap" title="叠加一条相似的真人轨迹作对照">
      <input type="checkbox" id="showHuman" checked> 真人对照
    </label>
    <select id="speed" title="播放速度">
      <option value="0.5">0.5x 慢放</option>
      <option value="1" selected>1.0x 原速</option>
      <option value="1.5">1.5x 加速</option>
    </select>
    <button id="startBtn">开始</button>
    <button id="resampleBtn" disabled title="同一对起终点换一条模型样本">换一条</button>
    <button id="stopBtn" disabled>停止</button>
  </div>
</div>
<canvas id="cv"></canvas>
<div id="metrics">
  <div><span class="k">■ 蓝线</span> 模型规划 &nbsp; <span class="p">■ 紫线</span> 真人对照 &nbsp; <span class="g">■ 绿线</span> 虚拟光标路径</div>
  <div class="note">真人轨迹按距离/方向/时长匹配，端点对齐并归一化时间轴</div>
  <div>规划时长 <b id="mDur">--</b> ms · 采样 <b id="mN">--</b> 点</div>
  <div>峰值速度位置 <b id="mPvp">--</b> <span class="p">对照 <b id="hPvp">--</b></span> <span class="h">均值 __HUMAN_PVP__</span></div>
  <div>路径比 <b id="mPath">--</b> <span class="p">对照 <b id="hPath">--</b></span> <span class="h">均值 __HUMAN_PATH__</span></div>
  <div>微抖动 <b id="mTrem">--</b> px <span class="p">对照 <b id="hTrem">--</b></span> <span class="h">均值 __HUMAN_TREM__</span></div>
  <div>真人原始时长 <b id="hDur">--</b> ms · 点击误差 <b id="mErr">--</b> px</div>
</div>
<div id="done"><h2 id="doneTitle">演示结束</h2><p id="doneBody"></p></div>
<div id="tip">点「开始」演示模型轨迹（每轮带真人式随机性）· 「换一条」重采样 · 不会移动你的真实鼠标</div>
<script>
const cv=document.getElementById('cv'),ctx=cv.getContext('2d',{alpha:false});
const bg=document.createElement('canvas'),bgx=bg.getContext('2d',{alpha:false});
const dpr=window.devicePixelRatio||1;
let W=0,H=0,running=false,playing=false,target=null,nextTarget=null,flash=null;
let plan=[],planT=[],human=[],actual=[],lastOffX=0,lastOffY=0,lastClient=null;
let cursor={x:0,y:0},roundStart={x:0,y:0},playStart=0,spawnT=0,pendingTimer=null,clickAnim=null;
let hits=0,miss=0,times=[],errs=[],round=0;
let bgDirty=true,rafLoop=0,rafIdle=0,lastFrame=0;
function resize(){W=innerWidth;H=innerHeight;cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);
  bg.width=cv.width;bg.height=cv.height;
  ctx.setTransform(dpr,0,0,dpr,0,0);bgx.setTransform(dpr,0,0,dpr,0,0);
  bgDirty=true;if(!lastClient)cursor={x:W*0.22,y:H*0.55};draw()}
function post(url,data){
  return fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(data||{})}).then(r=>r.ok?r:null).catch(()=>null);
}
function setEl(id,v){document.getElementById(id).textContent=v}
function updateHud(){
  setEl('hits',hits);setEl('miss',miss);
  setEl('avg',times.length?Math.round(times.reduce((a,b)=>a+b,0)/times.length):'--');
}
function makeTarget(prev){
  const r=12+Math.random()*36,pad=r+40,top=80;
  for(let k=0;k<80;k++){
    const x=pad+Math.random()*(W-2*pad),y=top+pad+Math.random()*(H-top-2*pad);
    if(!prev||Math.hypot(x-prev.x,y-prev.y)>=120)return {x,y,r};
  }
  return {x:W/2,y:H/2,r};
}
function spawnNext(){
  target=nextTarget||makeTarget(null);
  nextTarget=makeTarget(target);
  spawnT=performance.now();
  roundStart={x:cursor.x,y:cursor.y};
  plan=[];planT=[];human=[];actual=[[cursor.x,cursor.y]];
  bgDirty=true;
  setEl('mErr','--');
  requestPlan();
  draw();
}
function requestPlan(){
  if(!running||!target)return;
  playing=false;
  if(pendingTimer){clearTimeout(pendingTimer);pendingTimer=null}
  post('/plan',{startCssX:roundStart.x,startCssY:roundStart.y,
    cssX:target.x,cssY:target.y,r:target.r,
    dpr,offX:lastOffX,offY:lastOffY,
    speed:parseFloat(document.getElementById('speed').value)})
    .then(r=>r?r.json():null).then(d=>{
      if(!running||!target||!d||d.error)return;
      plan=d.points.map(p=>[p[0],p[1]]);
      planT=d.points.map(p=>p[2]);
      setEl('mDur',d.duration);setEl('mN',d.n);
      setEl('mPvp',d.peak_velocity_pos);setEl('mPath',d.path_ratio);
      setEl('mTrem',d.tremor_px);
      human=(d.human&&d.human.points)?d.human.points:[];
      if(d.human){
        setEl('hPvp',d.human.peak_velocity_pos);setEl('hPath',d.human.path_ratio);
        setEl('hTrem',d.human.tremor_px);setEl('hDur',d.human.raw_duration);
      }else{
        setEl('hPvp','--');setEl('hPath','--');setEl('hTrem','--');setEl('hDur','--');
      }
      actual=[[plan[0][0],plan[0][1]]];
      cursor={x:plan[0][0],y:plan[0][1]};
      bgDirty=true;
      playStart=performance.now();playing=true;
      draw();
    }).catch(()=>{});
}
function posAt(elapsed){
  const n=plan.length;
  if(!n)return cursor;
  if(elapsed<=0||n===1)return {x:plan[0][0],y:plan[0][1]};
  if(elapsed>=planT[n-1])return {x:plan[n-1][0],y:plan[n-1][1]};
  let i=1;while(i<n-1&&planT[i]<elapsed)i++;
  const t0=planT[i-1],t1=planT[i],f=t1>t0?(elapsed-t0)/(t1-t0):0;
  return {x:plan[i-1][0]+(plan[i][0]-plan[i-1][0])*f,
          y:plan[i-1][1]+(plan[i][1]-plan[i-1][1])*f};
}
function advance(){
  if(!playing||!plan.length)return;
  const speed=parseFloat(document.getElementById('speed').value);
  const elapsed=(performance.now()-playStart)*speed;
  cursor=posAt(elapsed);
  const last=actual[actual.length-1];
  if(!last||Math.hypot(cursor.x-last[0],cursor.y-last[1])>0.4){
    actual.push([cursor.x,cursor.y]);
    if(actual.length>600)actual.shift();
  }
  if(elapsed>=planT[planT.length-1])onArrive();
}
function onArrive(){
  playing=false;
  const d=Math.hypot(cursor.x-target.x,cursor.y-target.y);
  const ms=Math.round(performance.now()-playStart);
  clickAnim={x:cursor.x,y:cursor.y,t:performance.now()};
  errs.push(Math.round(d));
  if(d<=target.r){
    hits++;times.push(ms);
    flash={x:target.x,y:target.y,r:target.r,t:performance.now()};
    setEl('mErr',Math.round(d)+' px');
  }else{
    miss++;setEl('mErr',Math.round(d)+' px (脱靶)');
  }
  updateHud();
  pendingTimer=setTimeout(()=>{if(!running)return;round++;spawnNext();},220);
}
function showDone(title,body,isError){
  const d=document.getElementById('done');
  d.style.display='block';d.className=isError?'error':'';
  document.getElementById('doneTitle').textContent=title;
  document.getElementById('doneBody').innerHTML=body;
  setEl('tip',title+' · '+body.replace(/<[^>]+>/g,' '));
}
function stop(msg){
  if(!running)return;
  running=false;playing=false;
  if(pendingTimer){clearTimeout(pendingTimer);pendingTimer=null}
  document.getElementById('startBtn').disabled=false;
  document.getElementById('resampleBtn').disabled=true;
  document.getElementById('stopBtn').disabled=true;
  post('/stop');
  bgDirty=true;draw();
  const avg=times.length?Math.round(times.reduce((a,b)=>a+b,0)/times.length):'--';
  const avgErr=errs.length?Math.round(errs.reduce((a,b)=>a+b,0)/errs.length):'--';
  showDone(msg||'演示结束','命中 <b>'+hits+'</b> / 脱靶 '+miss+
    ' / 均时 '+avg+' ms / 平均点击误差 '+avgErr+' px<br>全程未移动真实鼠标，可以关闭本页面',false);
}
document.getElementById('startBtn').addEventListener('pointerdown',e=>{
  lastOffX=e.screenX-e.clientX;lastOffY=e.screenY-e.clientY;
  lastClient={x:e.clientX,y:e.clientY};
});
document.getElementById('startBtn').addEventListener('click',()=>{
  if(running)return;
  running=true;playing=false;hits=0;miss=0;times=[];errs=[];round=0;
  lastFrame=0;bgDirty=true;scheduleLoop();
  document.getElementById('startBtn').disabled=true;
  document.getElementById('resampleBtn').disabled=false;
  document.getElementById('stopBtn').disabled=false;
  document.getElementById('done').style.display='none';
  setEl('tip','虚拟光标正在演示模型轨迹 · 不会移动真实鼠标 · 点「停止」或按 Esc 结束');
  updateHud();
  post('/start',{dpr,offX:lastOffX,offY:lastOffY,
    speed:parseFloat(document.getElementById('speed').value)})
    .then(()=>{if(running)spawnNext();});
});
document.getElementById('resampleBtn').addEventListener('click',()=>{if(running)requestPlan()});
document.getElementById('stopBtn').addEventListener('click',()=>stop('已停止'));
addEventListener('keydown',e=>{if(e.key==='Escape')stop('已停止')});
cv.addEventListener('pointermove',e=>{
  lastOffX=e.screenX-e.clientX;lastOffY=e.screenY-e.clientY;
  lastClient={x:e.clientX,y:e.clientY};
  if(!playing){cursor={x:e.clientX,y:e.clientY};if(!running)requestDraw()}
});
function drawHuman(g){
  if(!document.getElementById('showHuman').checked||human.length<2)return;
  g.save();
  g.lineJoin='round';g.lineCap='round';
  g.beginPath();g.moveTo(human[0][0],human[0][1]);
  for(let i=1;i<human.length;i++)g.lineTo(human[i][0],human[i][1]);
  g.strokeStyle='rgba(192,132,252,.85)';g.lineWidth=2;g.stroke();
  g.fillStyle='rgba(232,121,249,.65)';
  for(let i=5;i<human.length;i+=7){
    g.beginPath();g.arc(human[i][0],human[i][1],1.5,0,Math.PI*2);g.fill();
  }
  g.restore();
}
function drawPlan(g){
  if(plan.length<2)return;
  g.save();
  g.lineJoin='round';g.lineCap='round';
  g.beginPath();g.moveTo(plan[0][0],plan[0][1]);
  for(let i=1;i<plan.length;i++)g.lineTo(plan[i][0],plan[i][1]);
  g.strokeStyle='rgba(56,189,248,.85)';g.lineWidth=2;g.stroke();
  g.fillStyle='rgba(56,189,248,.55)';
  for(let i=6;i<plan.length;i+=8){
    g.beginPath();g.arc(plan[i][0],plan[i][1],1.7,0,Math.PI*2);g.fill();
  }
  const a=plan[0];
  g.strokeStyle='rgba(56,189,248,.7)';g.lineWidth=1.5;
  g.beginPath();g.moveTo(a[0]-6,a[1]);g.lineTo(a[0]+6,a[1]);
  g.moveTo(a[0],a[1]-6);g.lineTo(a[0],a[1]+6);g.stroke();
  g.restore();
}
function drawActual(){
  if(actual.length<2)return;
  ctx.save();
  ctx.beginPath();ctx.moveTo(actual[0][0],actual[0][1]);
  for(let i=1;i<actual.length;i++)ctx.lineTo(actual[i][0],actual[i][1]);
  ctx.strokeStyle='rgba(63,185,80,.75)';ctx.lineWidth=2;ctx.stroke();
  ctx.restore();
}
function drawCursor(){
  const x=cursor.x,y=cursor.y;
  if(clickAnim&&performance.now()-clickAnim.t<220){
    const a=1-(performance.now()-clickAnim.t)/220;
    ctx.save();
    ctx.beginPath();ctx.arc(clickAnim.x,clickAnim.y,6+22*(1-a),0,Math.PI*2);
    ctx.strokeStyle='rgba(248,250,252,'+(a*0.85)+')';ctx.lineWidth=2;ctx.stroke();
    ctx.restore();
  }
  const press=clickAnim&&performance.now()-clickAnim.t<120?0.86:1;
  ctx.save();
  ctx.translate(x,y);
  ctx.scale(press,press);
  ctx.beginPath();
  ctx.moveTo(0,0);ctx.lineTo(0,19);ctx.lineTo(4.6,15.2);
  ctx.lineTo(7.9,21.6);ctx.lineTo(10.7,20.3);ctx.lineTo(7.4,14.0);
  ctx.lineTo(13.2,13.6);ctx.closePath();
  ctx.fillStyle='#f8fafc';ctx.fill();
  ctx.lineJoin='round';ctx.lineWidth=1.6;ctx.strokeStyle='#0f172a';ctx.stroke();
  ctx.restore();
}
function renderBg(){
  bgx.fillStyle='#11151c';bgx.fillRect(0,0,W,H);
  if(nextTarget&&running){
    const na=0.25;
    bgx.save();
    bgx.setLineDash([4,8]);bgx.lineDashOffset=0;
    bgx.beginPath();bgx.arc(nextTarget.x,nextTarget.y,nextTarget.r,0,Math.PI*2);
    bgx.strokeStyle='rgba(245,158,11,'+na+')';bgx.lineWidth=2;bgx.stroke();
    bgx.setLineDash([]);
    bgx.beginPath();bgx.arc(nextTarget.x,nextTarget.y,3,0,Math.PI*2);
    bgx.fillStyle='rgba(245,158,11,'+na+')';bgx.fill();
    bgx.font='11px system-ui,sans-serif';bgx.fillStyle='rgba(245,158,11,'+na+')';
    bgx.textAlign='center';bgx.fillText('下一靶',nextTarget.x,nextTarget.y-nextTarget.r-8);
    bgx.restore();
  }
  drawHuman(bgx);drawPlan(bgx);
  bgDirty=false;
}
function draw(){
  if(bgDirty)renderBg();
  ctx.drawImage(bg,0,0,W,H);
  if(flash&&performance.now()-flash.t<220){
    const a=1-(performance.now()-flash.t)/220;
    ctx.beginPath();ctx.arc(flash.x,flash.y,flash.r+12*(1-a),0,Math.PI*2);
    ctx.strokeStyle='rgba(63,185,80,'+a+')';ctx.lineWidth=3;ctx.stroke();
  }
  drawActual();
  if(target&&running){
    ctx.save();
    ctx.translate(target.x,target.y);ctx.rotate(performance.now()/650);
    ctx.beginPath();
    for(let k=0;k<3;k++){
      const a0=k*Math.PI*2/3,a1=a0+0.85;
      ctx.moveTo(Math.cos(a0)*(target.r+6),Math.sin(a0)*(target.r+6));
      ctx.arc(0,0,target.r+6,a0,a1);
    }
    ctx.strokeStyle='#93c5fd';ctx.lineWidth=2;ctx.stroke();
    ctx.restore();
    const pulse=1+0.03*Math.sin(performance.now()/220);
    ctx.beginPath();ctx.arc(target.x,target.y,target.r*pulse,0,Math.PI*2);
    ctx.fillStyle='#2563eb';ctx.fill();
    ctx.lineWidth=2;ctx.strokeStyle='#93c5fd';ctx.stroke();
    ctx.beginPath();ctx.arc(target.x,target.y,3,0,Math.PI*2);
    ctx.fillStyle='#e6edf3';ctx.fill();
  }
  drawCursor();
}
function scheduleLoop(){if(!rafLoop)rafLoop=requestAnimationFrame(tick)}
function tick(ts){
  rafLoop=0;
  if(!running)return;                       // 未开始时完全停止渲染循环
  if(lastFrame&&ts-lastFrame<15.5){scheduleLoop();return}  // 高刷屏节流到约 60fps
  lastFrame=ts;advance();draw();scheduleLoop();
}
function requestDraw(){
  if(running||rafIdle)return;
  rafIdle=requestAnimationFrame(()=>{rafIdle=0;draw()});
}
document.getElementById('showHuman').addEventListener('change',()=>{bgDirty=true;draw()});
addEventListener('resize',resize);
resize();updateHud();draw();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code=204, body=None, ctype="application/json"):
        if body is None:
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/":
            html = (PAGE
                    .replace("__HUMAN_PVP__", str(HUMAN_REF["peak_velocity_pos"]))
                    .replace("__HUMAN_PATH__", str(HUMAN_REF["path_ratio"]))
                    .replace("__HUMAN_TREM__", str(HUMAN_REF["tremor_px"])))
            raw = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/status":
            self._send(200, {"running": RUNNING["value"], "view": VIEWPORT})
        else:
            self._send(404)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except Exception:
            self._send(400, {"error": "bad request"})
            return
        if self.path == "/start":
            VIEWPORT.update({"dpr": float(data.get("dpr") or 1.0),
                             "offX": float(data.get("offX") or 0.0),
                             "offY": float(data.get("offY") or 0.0)})
            SPEED["value"] = max(0.25, min(3.0, float(data.get("speed") or 1.0)))
            RUNNING["value"] = True
            print("演示开始：速度 %.2fx，虚拟桌面 %dx%d（虚拟光标模式，不注入鼠标）" %
                  (SPEED["value"], VIRTUAL[2], VIRTUAL[3]), flush=True)
            self._send()
        elif self.path == "/stop":
            RUNNING["value"] = False
            print("演示停止。", flush=True)
            self._send()
        elif self.path == "/plan":
            if not RUNNING["value"]:
                self._send(409, {"error": "not running"})
                return
            try:
                VIEWPORT.update({"dpr": float(data.get("dpr") or VIEWPORT["dpr"]),
                                 "offX": float(data.get("offX") or 0.0),
                                 "offY": float(data.get("offY") or 0.0)})
                dpr = VIEWPORT["dpr"]
                offX, offY = VIEWPORT["offX"], VIEWPORT["offY"]
                sx = (float(data["startCssX"]) + offX) * dpr
                sy = (float(data["startCssY"]) + offY) * dpr
                tx = (float(data["cssX"]) + offX) * dpr
                ty = (float(data["cssY"]) + offY) * dpr
                radius = float(data.get("r") or 24.0)
                pts = plan_trajectory(sx, sy, tx, ty, radius * 2.0 * dpr)
                k = bl.kinematics(pts)
                dur = max(pts[-1][2] - pts[0][2], 50.0)
                t0 = pts[0][2]
                out = [[round(x / dpr - offX, 1), round(y / dpr - offY, 1),
                        round(tm - t0, 1)] for x, y, tm in pts]
                human_out = None
                start_m, _ = to_model_space(sx, sy)
                end_m, _ = to_model_space(tx, ty)
                h = match_human(start_m, end_m, dur)
                if h:
                    ha = align_human(h, start_m, end_m, dur)
                    if ha:
                        human_out = {
                            "points": model_to_viewport(ha),
                            "peak_velocity_pos": round(h["k"].get("peak_velocity_pos", 0), 3),
                            "path_ratio": round(h["k"].get("path_ratio", 0), 3),
                            "tremor_px": round(h["k"].get("tremor_px", 0), 3),
                            "raw_duration": round(h["dur"], 1),
                            "sid": h["sid"],
                        }
                self._send(200, {
                    "points": out,
                    "duration": round(dur, 1),
                    "n": len(pts),
                    "peak_velocity_pos": round(k.get("peak_velocity_pos", 0), 3),
                    "path_ratio": round(k.get("path_ratio", 0), 3),
                    "tremor_px": round(k.get("tremor_px", 0), 3),
                    "human": human_out,
                })
            except Exception as e:
                traceback.print_exc()
                self._send(500, {"error": str(e)})
        else:
            self._send(404)


def training_screen(path):
    """复现 baseline.load_strokes 的画布扩展逻辑，得到训练时的归一化基准。"""
    screen = (1920, 1080)
    max_x = max_y = -1.0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            screen = tuple(d.get("screen", screen))
            max_x, max_y = max(max_x, float(d["x"])), max(max_y, float(d["y"]))
    return (max(screen[0], int(math.ceil(max_x)) + 1),
            max(screen[1], int(math.ceil(max_y)) + 1))


def load_human_library(path):
    """一次读入全部真人轨迹，供对照匹配与运动学参考。"""
    try:
        strokes = bl.load_strokes(path)
    except Exception:
        traceback.print_exc()
        return []
    lib = []
    for s in strokes:
        pts = s["points"]
        if len(pts) < 20:
            continue
        x0, y0, t0 = pts[0]
        x1, y1, t_end = pts[-1]
        dist = math.hypot(x1 - x0, y1 - y0)
        dur = t_end - t0
        if dist < 40.0 or dur < 30.0 or dur > 2500.0:
            continue
        step = max(1, len(pts) // 120)
        sub = pts[::step]
        if sub[-1] != pts[-1]:
            sub = sub + [pts[-1]]
        k = bl.kinematics(pts)
        if not k:
            continue
        lib.append({
            "pts": sub,
            "dist": dist,
            "angle": math.atan2(y1 - y0, x1 - x0),
            "dur": dur,
            "k": k,
            "sid": s["sid"],
        })
    return lib


def human_reference():
    """从真人轨迹库抽样计算运动学中位数，用于页面对比。"""
    fallback = {"peak_velocity_pos": 0.203, "path_ratio": 1.014, "tremor_px": 0.630}
    if not HUMAN_LIBRARY:
        return fallback
    step = max(1, len(HUMAN_LIBRARY) // 200)
    ks = [h["k"] for h in HUMAN_LIBRARY[::step]]
    if not ks:
        return fallback
    return {key: round(st.median(k[key] for k in ks), 3)
            for key in ("peak_velocity_pos", "path_ratio", "tremor_px")}


def match_human(start_m, end_m, model_dur):
    """按距离/方向/时长挑最接近的真人轨迹（从 top-K 随机取，避免重复）。"""
    if not HUMAN_LIBRARY:
        return None
    dx, dy = end_m[0] - start_m[0], end_m[1] - start_m[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return None
    ang = math.atan2(dy, dx)
    scored = []
    for h in HUMAN_LIBRARY:
        d_log = abs(math.log(max(h["dist"], 1.0) / dist))
        da = abs((h["angle"] - ang + math.pi) % (2 * math.pi) - math.pi)
        dt = abs(math.log(max(h["dur"], 1.0) / max(model_dur, 1.0)))
        scored.append((d_log * 1.2 + da * 0.8 + dt * 0.35, h))
    scored.sort(key=lambda z: z[0])
    return random.choice(scored[:min(8, len(scored))])[1]


def align_human(h, start_m, end_m, model_dur):
    """把真人轨迹端点锚定到当前起终点，并按模型时长归一化时间轴。"""
    pts = h["pts"]
    ax, ay, t0 = pts[0]
    bx, by, _ = pts[-1]
    l1 = math.hypot(bx - ax, by - ay)
    if l1 < 1.0:
        return None
    ux, uy = (bx - ax) / l1, (by - ay) / l1
    px, py = -uy, ux
    sx, sy = start_m
    ex, ey = end_m
    l2 = math.hypot(ex - sx, ey - sy)
    if l2 < 1.0:
        return None
    u2x, u2y = (ex - sx) / l2, (ey - sy) / l2
    p2x, p2y = -u2y, u2x
    ratio = l2 / l1
    t_scale = model_dur / max(h["dur"], 1.0)
    out = []
    for x, y, tm in pts:
        along = ((x - ax) * ux + (y - ay) * uy) * ratio
        perp = ((x - ax) * px + (y - ay) * py) * ratio
        out.append((sx + along * u2x + perp * p2x,
                    sy + along * u2y + perp * p2y,
                    (tm - t0) * t_scale))
    out[0] = (sx, sy, out[0][2])
    out[-1] = (ex, ey, out[-1][2])
    return out


def trace_viewport(pts):
    """物理坐标轨迹 → 页面视口坐标，供 canvas 绘制。"""
    dpr = VIEWPORT["dpr"]
    return [[round(x / dpr - VIEWPORT["offX"], 1), round(y / dpr - VIEWPORT["offY"], 1)]
            for x, y, _ in pts]


def model_to_viewport(pts):
    """训练画布坐标轨迹 → 页面视口坐标。"""
    vx, vy, vw, vh = VIRTUAL
    kx, ky = vw / MODEL_SCREEN[0], vh / MODEL_SCREEN[1]
    return trace_viewport([(vx + x * kx, vy + y * ky, tm) for x, y, tm in pts])


def to_model_space(x, y):
    """物理屏幕坐标 → 训练画布坐标（保证与训练时的归一化基准一致）。"""
    vx, vy, vw, vh = VIRTUAL
    sx, sy = vw / MODEL_SCREEN[0], vh / MODEL_SCREEN[1]
    return ((x - vx) / sx, (y - vy) / sy), (sx, sy)


def plan_trajectory(sx, sy, tx, ty, width_px):
    """模型均值轨迹 + 条件匹配的真人残差扰动，映射回物理屏幕坐标。"""
    start_m, (kx, ky) = to_model_space(sx, sy)
    end_m, _ = to_model_space(tx, ty)
    width = max(6.0, width_px / kx)
    duration_scale = math.exp(random.gauss(-0.039, 0.193))  # 真人 Fitts 时长残差分布（1178 轮重估）
    duration = bl.fitts_duration(math.hypot(end_m[0] - start_m[0], end_m[1] - start_m[1]),
                                 width, PARAMS) * duration_scale
    traj = t.generate_sampled_trajectory(
        MODEL, SAMPLER, PARAMS, start_m, end_m, MODEL_SCREEN,
        width=width, duration=duration, device="cpu",
    )
    vx, vy, _, _ = VIRTUAL
    pts = [(vx + x * kx, vy + y * ky, tm) for x, y, tm in traj]
    pts[0] = (sx, sy, pts[0][2])
    pts[-1] = (tx, ty, pts[-1][2])
    return pts


def main():
    global MODEL, PARAMS, MODEL_SCREEN, VIRTUAL, HUMAN_REF, HUMAN_LIBRARY, SAMPLER
    parser = argparse.ArgumentParser(description="鼠标轨迹模型演示靶场（虚拟光标，不移动真实鼠标）")
    parser.add_argument("--model", default=os.path.join(_HERE, "models", "model.pt"),
                        help="训练好的模型文件（默认 models/model.pt）")
    parser.add_argument("--port", type=int, default=8766, help="本地服务端口")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    # 小模型单样本推理：限制 PyTorch 线程数。默认多线程（如 14 线程）会让每次 /plan 唤醒全部核心，
    # 实测 CPU 总时间约 73ms/次；单线程反而延迟更低（2.9ms vs 5.2ms）且 CPU 时间降到约 6ms/次。
    t.torch.set_num_threads(1)

    if sys.platform != "win32":
        raise SystemExit("该演示通过 Win32 GetSystemMetrics 读取虚拟桌面尺寸，仅支持 Windows。")

    here = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = args.model if os.path.isabs(args.model) else os.path.join(here, args.model)
    if not os.path.exists(ckpt_path):
        raise SystemExit("找不到模型文件：%s" % ckpt_path)
    ckpt = t.torch.load(ckpt_path, map_location="cpu", weights_only=False)
    MODEL = t.ResidualTCN(n_points=ckpt["config"]["n_points"],
                          latent_dim=ckpt.get("latent_dim", 8))
    MODEL.load_state_dict(ckpt["state_dict"])
    MODEL.eval()
    PARAMS = ckpt["params"]
    print("模型：CVAE 潜变量维度 %d" % MODEL.latent_dim, flush=True)

    # 读取训练数据的实际统一画布作为模型归一化基准（与 baseline.load_strokes 一致）
    clean_path = os.path.join(here, "data", "game_data_all.clean.jsonl")
    if os.path.exists(clean_path):
        MODEL_SCREEN = training_screen(clean_path)
        HUMAN_LIBRARY = load_human_library(clean_path)
    else:
        MODEL_SCREEN = (2519.0, 1336.0)
    HUMAN_REF = human_reference()
    print("真人对照库：%d 条轨迹" % len(HUMAN_LIBRARY), flush=True)
    _t0 = time.time()
    strokes = bl.load_strokes(clean_path, max_path_ratio=2.5) if os.path.exists(clean_path) else []
    SAMPLER = t.ConditionalResidualSampler(MODEL, PARAMS, strokes, MODEL_SCREEN)
    print("条件残差扰动库：%d 条（构建 %.1fs）" % (len(SAMPLER.items), time.time() - _t0), flush=True)

    vx, vy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
    vw, vh = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
    VIRTUAL = (vx, vy, vw, vh)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    url = "http://127.0.0.1:%d/" % args.port
    print("模型演示靶场已启动：%s" % url, flush=True)
    print("虚拟桌面 %dx%d（原点 %d,%d）| 模型画布 %dx%d | 参数 %s" %
          (vw, vh, vx, vy, int(MODEL_SCREEN[0]), int(MODEL_SCREEN[1]),
           os.path.basename(ckpt_path)), flush=True)
    print("虚拟光标模式：全程不注入鼠标事件、不移动真实鼠标；点「停止」或按 Ctrl+C 退出。", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        RUNNING["value"] = False
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
