"""点击靶游戏 + 1000Hz 鼠标轨迹采集（零第三方依赖）。

运行：
    python game_collect.py                      # 默认写入 data/game_data_<时间戳>.jsonl

会自动打开本地靶场页面 http://127.0.0.1:8765/，点击圆靶即可采集。
达到设定轮数后弹出结果框，可点「开启下一轮」继续采集（多轮累计到同一批文件），
或点「结束并保存」导出；右上方也随时可结束并保存。
每轮目标的精确坐标与半径由页面上报，与全局鼠标钩子共享同一时间基准，
停止后自动对齐并输出（默认自动追加 _YYYYMMDD_HHMMSS 时间戳，多轮采集不覆盖）：
    <stem>_<时间戳>.jsonl          全量鼠标点流（按点击分段，collect.py 兼容格式）
    <stem>_<时间戳>.meta.jsonl     每轮目标真值（起点/终点/半径/距离/时长/命中误差）
    <stem>_<时间戳>.clean.jsonl    仅保留命中靶子的轮次，可直接喂给 baseline.py / train.py

只记录坐标、时间戳与按键事件，不录屏、不采集窗口标题或输入内容。
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import collect as cap
import baseline as bl

GAME_EVENTS = []
GAME_LOCK = threading.Lock()
QUIT_EVENT = threading.Event()
HTTPD = None
GOAL_VALUE = 300
SAVE_STATUS = {"state": "saving", "saved": 0, "error": ""}

PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>鼠标轨迹采集靶场</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:100%;height:100%;overflow:hidden;background:#11151c;color:#e6edf3;
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif;user-select:none}
canvas{display:block;width:100%;height:100%;cursor:default}
#hud{position:fixed;top:0;left:0;right:0;height:52px;display:flex;align-items:center;
  justify-content:space-between;padding:0 24px;background:rgba(17,21,28,.85);
  border-bottom:1px solid #262d38;font-size:14px;pointer-events:none}
#hud b{font-weight:600;font-variant-numeric:tabular-nums}
#stat span{margin-left:20px;color:#8b949e}
#stat b{color:#e6edf3}
#goalInput{pointer-events:auto;width:64px;background:#1f2937;color:#e6edf3;
  border:1px solid #374151;border-radius:4px;padding:2px 6px;font-size:13px;
  font-variant-numeric:tabular-nums;text-align:center;margin:0 3px}
#goalInput:focus{outline:1px solid #60a5fa}
#quit{pointer-events:auto;background:#1f2937;color:#e6edf3;border:1px solid #374151;
  border-radius:6px;padding:6px 14px;font-size:13px;cursor:pointer;margin-left:20px}
#quit:hover{background:#374151}
#quit:disabled{opacity:.5;cursor:default}
#bar{position:fixed;top:52px;left:0;height:3px;background:#3b82f6;width:0;transition:width .2s}
#tip{position:fixed;bottom:18px;left:0;right:0;text-align:center;font-size:13px;
  color:#8b949e;pointer-events:none}
#done{position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);display:none;
  background:#1b222d;border:1px solid #303a49;border-radius:12px;padding:26px 36px;
  text-align:center;min-width:340px;box-shadow:0 12px 40px rgba(0,0,0,.5)}
#done h2{font-size:18px;margin-bottom:12px;color:#3fb950}
#done p{font-size:13px;color:#8b949e;line-height:1.9}
#done.error h2{color:#f85149}
#doneBtns{display:flex;gap:12px;justify-content:center;margin-top:18px}
#done button{background:#1f2937;color:#e6edf3;border:1px solid #374151;border-radius:6px;
  padding:8px 18px;font-size:13px;cursor:pointer}
#done button:hover{background:#374151}
#nextRoundBtn{background:#238636!important;border-color:#2ea043!important;color:#fff!important;font-weight:600}
#nextRoundBtn:hover{background:#2ea043!important}
</style></head><body>
<div id="hud"><div>鼠标轨迹采集靶场</div><div id="stat">
  <span>命中 <b id="hits">0</b></span><span>脱靶 <b id="miss">0</b></span>
  <span>均时 <b id="avg">--</b> ms</span><span>目标 <input id="goalInput" type="number" min="1" max="5000" value="__GOAL__"> 轮</span>
</div><button id="quit">结束并保存</button></div><div id="bar"></div>
<canvas id="cv"></canvas>
<div id="done"><h2 id="doneTitle">采集完成</h2><p id="doneBody"></p>
  <div id="doneBtns" style="display:none">
    <button id="nextRoundBtn">开启下一轮</button>
    <button id="doneQuitBtn">结束并保存</button>
  </div>
</div>
<div id="tip">点击实心靶采集 · 虚线圈为下一靶预告，可提前规划移动 · 顶部可改轮数</div>
<script>
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
let dpr=window.devicePixelRatio||1, W=0, H=0;
let round=0,hits=0,miss=0,times=[],totalHits=0,totalMiss=0,roundNo=1;
let target=null,nextTarget=null,spawnT=0,flash=null;
let lastOffX=0,lastOffY=0;
let goal=__GOAL__, finished=false, paused=false;
function resize(){W=innerWidth;H=innerHeight;cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);draw()}
function send(type,targetObj,extra={}){
  return fetch('/event',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(Object.assign({type,round,dpr,offX:lastOffX,offY:lastOffY,
      x:targetObj?targetObj.x:null,y:targetObj?targetObj.y:null,
      r:targetObj?targetObj.r:null},extra))}).catch(()=>{});
}
function showDone(title,body,isError,showNext){
  const d=document.getElementById('done');
  d.style.display='block';d.className=isError?'error':'';
  document.getElementById('doneTitle').textContent=title;
  document.getElementById('doneBody').innerHTML=body;
  document.getElementById('doneBtns').style.display=showNext?'flex':'none';
}
function pollStatus(){
  fetch('/status',{cache:'no-store'}).then(r=>r.json()).then(s=>{
    if(s.state==='done'){
      const avg=times.length?Math.round(times.reduce((a,b)=>a+b,0)/times.length):'--';
      const tip=document.getElementById('tip');
      tip.textContent='数据已保存 · 累计有效轨迹 '+s.saved+' 轮 · 可关闭本页面';
      tip.style.color='#3fb950';
      showDone('数据已保存','累计有效轨迹 <b>'+s.saved+'</b> 轮<br>本次命中 '+totalHits+' / 脱靶 '+totalMiss+
        (times.length?' / 本轮均时 '+avg+' ms':'')+'<br>可以关闭本页面，查看控制台输出',false,false);
    }else if(s.state==='error'){
      const tip=document.getElementById('tip');
      tip.textContent='保存失败 · 请查看控制台输出';tip.style.color='#f85149';
      showDone('保存失败',String(s.error||'未知错误')+'<br>请查看控制台 traceback',true,false);
    }else{
      setTimeout(pollStatus,300);
    }
  }).catch(()=>{
    const tip=document.getElementById('tip');
    tip.textContent='采集服务已停止 · 请查看控制台输出确认保存结果';tip.style.color='#f85149';
    showDone('采集服务已停止','请查看控制台输出确认保存结果',false,false);
  });
}
function pauseRound(msg){
  if(finished||paused)return;
  paused=true;target=null;nextTarget=null;
  document.getElementById('tip').textContent=msg;
  document.getElementById('tip').style.color='#3fb950';
  document.getElementById('quit').disabled=true;
  document.getElementById('goalInput').disabled=true;
  send('round_done',null,{totalHits,totalMiss,roundNo});
  const avg=times.length?Math.round(times.reduce((a,b)=>a+b,0)/times.length):'--';
  showDone('第 '+roundNo+' 轮采集完成',
    '本轮命中 <b>'+hits+'</b> 轮 · 脱靶 '+miss+' · 均时 '+avg+' ms<br>'+
    '累计命中 <b>'+totalHits+'</b> 轮 · 原始数据已持续写入<br>'+
    '可点「开启下一轮」继续采集，或「结束并保存」导出',false,true);
}
function startNextRound(){
  if(finished||!paused)return;
  paused=false;roundNo++;hits=0;miss=0;times=[];
  document.getElementById('done').style.display='none';
  document.getElementById('quit').disabled=false;
  document.getElementById('goalInput').disabled=false;
  const tip=document.getElementById('tip');
  tip.textContent='第 '+roundNo+' 轮开始 · 点击实心靶采集 · 顶部可改本轮目标轮数';
  tip.style.color='#8b949e';
  send('next_round',null,{roundNo,goal});
  updateHud();
  nextTarget=makeTarget();activateNext();
}
function finish(msg){
  if(finished)return;
  finished=true;paused=false;target=null;nextTarget=null;
  document.getElementById('done').style.display='none';
  document.getElementById('tip').textContent=msg;
  document.getElementById('tip').style.color='#8b949e';
  document.getElementById('quit').disabled=true;
  document.getElementById('goalInput').disabled=true;
  fetch('/quit',{method:'POST'}).catch(()=>{});
  pollStatus();
}
document.getElementById('quit').addEventListener('click',()=>finish('正在保存数据，请稍候…'));
document.getElementById('nextRoundBtn').addEventListener('click',startNextRound);
document.getElementById('doneQuitBtn').addEventListener('click',()=>finish('正在保存数据，请稍候…'));
document.getElementById('goalInput').addEventListener('change',e=>{
  const v=Math.max(1,Math.min(5000,parseInt(e.target.value)||goal));
  goal=v;e.target.value=v;updateHud();
  if(!paused&&!finished&&hits>=goal)pauseRound('已达设定轮数，可选择开启下一轮或结束并保存');
});
function makeTarget(avoid){
  const r=12+Math.random()*36;
  const pad=r+40, top=80;
  const w=Math.max(1,W-2*pad), h=Math.max(1,H-top-2*pad);
  const minDist=avoid?Math.max(120,avoid.r+r+60):0;
  for(let i=0;i<12;i++){
    const x=pad+Math.random()*w, y=top+pad+Math.random()*h;
    if(!avoid||Math.hypot(x-avoid.x,y-avoid.y)>=minDist)return {x,y,r};
  }
  return {x:pad+Math.random()*w,y:top+pad+Math.random()*h,r};
}
function activateNext(){
  round++;
  target=nextTarget||makeTarget();
  spawnT=performance.now();
  send('spawn',target);
  nextTarget=makeTarget(target);
  draw();
}
function updateHud(){
  document.getElementById('hits').textContent=hits;
  document.getElementById('miss').textContent=miss;
  document.getElementById('avg').textContent=times.length?Math.round(times.reduce((a,b)=>a+b,0)/times.length):'--';
  document.getElementById('bar').style.width=Math.min(100,hits/goal*100)+'%';
}
function draw(){
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle='#11151c';ctx.fillRect(0,0,W,H);
  if(flash&&performance.now()-flash.t<180){
    const a=1-(performance.now()-flash.t)/180;
    ctx.beginPath();ctx.arc(flash.x,flash.y,flash.r+10*(1-a),0,Math.PI*2);
    ctx.strokeStyle='rgba(63,185,80,'+a+')';ctx.lineWidth=3;ctx.stroke();
  }
  if(target&&nextTarget&&hits<goal&&!finished&&!paused){
    const na=0.25; // 下一靶透明度 75%（不透明度 25%），静态不旋转
    ctx.save();
    ctx.setLineDash([3,7]);ctx.strokeStyle='rgba(245,158,11,.08)';ctx.lineWidth=1.5;
    ctx.beginPath();ctx.moveTo(target.x,target.y);ctx.lineTo(nextTarget.x,nextTarget.y);ctx.stroke();
    ctx.setLineDash([6,5]);ctx.lineDashOffset=0;
    ctx.beginPath();ctx.arc(nextTarget.x,nextTarget.y,nextTarget.r,0,Math.PI*2);
    ctx.strokeStyle='rgba(245,158,11,'+na+')';ctx.lineWidth=1.5;ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();ctx.arc(nextTarget.x,nextTarget.y,3,0,Math.PI*2);
    ctx.fillStyle='rgba(245,158,11,'+na+')';ctx.fill();
    ctx.font='11px system-ui,sans-serif';ctx.fillStyle='rgba(245,158,11,'+na+')';
    ctx.textAlign='center';ctx.fillText('下一靶',nextTarget.x,nextTarget.y-nextTarget.r-8);
    ctx.restore();
  }
  if(target&&hits<goal&&!finished&&!paused){
    const pulse=1+0.03*Math.sin(performance.now()/220);
    ctx.beginPath();ctx.arc(target.x,target.y,target.r*pulse,0,Math.PI*2);
    ctx.fillStyle='#2563eb';ctx.fill();
    ctx.lineWidth=2;ctx.strokeStyle='#93c5fd';ctx.stroke();
    ctx.save();
    ctx.translate(target.x,target.y);
    ctx.rotate(performance.now()/650);
    ctx.lineWidth=2;ctx.strokeStyle='rgba(147,197,253,.9)';
    for(let k=0;k<3;k++){
      const a0=k*Math.PI*2/3;
      ctx.beginPath();ctx.arc(0,0,target.r+7,a0,a0+0.55);ctx.stroke();
    }
    ctx.restore();
    ctx.beginPath();ctx.arc(target.x,target.y,3,0,Math.PI*2);
    ctx.fillStyle='#e6edf3';ctx.fill();
  }
}
function loop(){draw();requestAnimationFrame(loop)}
cv.addEventListener('pointerdown',e=>{
  lastOffX=e.screenX-e.clientX;
  lastOffY=e.screenY-e.clientY;
  if(!target||finished||paused||hits>=goal)return;
  const d=Math.hypot(e.clientX-target.x,e.clientY-target.y);
  if(d<=target.r){
    const ms=Math.round(performance.now()-spawnT);
    hits++;totalHits++;times.push(ms);
    flash={x:target.x,y:target.y,r:target.r,t:performance.now()};
    const p=send('hit',target,{ms,error:Math.round(d),roundNo});
    updateHud();
    if(hits<goal)activateNext();
    else p.then(()=>pauseRound('第 '+roundNo+' 轮已达 '+goal+' 次命中，可开启下一轮或结束并保存'));
  }else{
    miss++;totalMiss++;send('miss',target,{px:Math.round(e.clientX),py:Math.round(e.clientY),roundNo});
    updateHud();
  }
});
addEventListener('resize',resize);
resize();updateHud();nextTarget=makeTarget();activateNext();loop();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/status":
            body = json.dumps(SAVE_STATUS, ensure_ascii=False).encode("utf-8")
            ctype = "application/json; charset=utf-8"
        else:
            body = PAGE.replace("__GOAL__", str(GOAL_VALUE)).encode("utf-8")
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/quit":
            QUIT_EVENT.set()
            self.send_response(204)
            self.end_headers()
            return
        t = time.perf_counter() * 1000.0  # 与 collect.py 鼠标时间戳同基准
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n))
            data["t"] = round(t, 3)
            with GAME_LOCK:
                GAME_EVENTS.append(data)
            if data.get("type") == "round_done":
                print("第 %s 轮采集完成（累计命中 %s 次）；等待页面点「开启下一轮」或「结束并保存」"
                      % (data.get("roundNo"), data.get("totalHits")), flush=True)
            elif data.get("type") == "next_round":
                print("开启第 %s 轮采集（本轮目标 %s 次命中）"
                      % (data.get("roundNo"), data.get("goal")), flush=True)
        except Exception:
            pass
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


def align_and_export(data_path, out_clean):
    """把鼠标 stroke 与游戏 hit 事件按时间对齐，输出真值表与干净训练集。"""
    strokes = bl.load_strokes(data_path)
    hits = sorted([e for e in GAME_EVENTS if e.get("type") == "hit"], key=lambda e: e["t"])
    used = set()
    meta = []
    clean_rows = []
    with open(data_path, "r", encoding="utf-8") as f:
        raw = [json.loads(line) for line in f if line.strip()]
    by_sid = {}
    for r in raw:
        by_sid.setdefault(r["sid"], []).append(r)

    for h in hits:
        # 找结束时间最接近该 hit 的 stroke（容差 150ms）
        best = None
        best_dt = 150.0
        for st in strokes:
            if st["sid"] in used:
                continue
            dt = abs(st["points"][-1][2] - h["t"])
            if dt < best_dt:
                best_dt, best = dt, st
        if best is None:
            continue
        used.add(best["sid"])
        pts = best["points"]
        dpr = float(h.get("dpr") or 1.0)
        off_x = float(h.get("offX") or 0.0)
        off_y = float(h.get("offY") or 0.0)
        tx = (float(h["x"]) + off_x) * dpr if h.get("x") is not None else pts[-1][0]
        ty = (float(h["y"]) + off_y) * dpr if h.get("y") is not None else pts[-1][1]
        radius = float(h["r"]) * dpr if h.get("r") is not None else 24.0
        k = bl.kinematics(pts)
        if k.get("distance", 0.0) < 30.0 or k.get("path_ratio", 0.0) > 2.5:
            continue
        meta.append({
            "sid": best["sid"], "round": h["round"], "align_ms": round(best_dt, 2),
            "screen": list(best["screen"]),
            "start": [round(pts[0][0], 2), round(pts[0][1], 2)],
            "end": [round(pts[-1][0], 2), round(pts[-1][1], 2)],
            "target_x": round(tx, 2), "target_y": round(ty, 2),
            "radius": round(radius, 2), "width": round(radius * 2, 2),
            "distance": round(k.get("distance", 0.0), 2),
            "duration": round(k.get("duration", 0.0), 3),
            "path_ratio": round(k.get("path_ratio", 0.0), 3),
            "click_error": h.get("error"),
            "target_err_px": round(math.hypot(pts[-1][0] - tx, pts[-1][1] - ty), 2),
            "reaction_ms": h.get("ms"),
        })
        for row in by_sid[best["sid"]]:
            clean_rows.append(row)

    # 重排 sid 为 0..N-1，便于下游读取
    remap = {m["sid"]: i for i, m in enumerate(meta)}
    os.makedirs(os.path.dirname(os.path.abspath(out_clean)), exist_ok=True)
    with open(out_clean, "w", encoding="utf-8") as f:
        for row in clean_rows:
            row["sid"] = remap[row["sid"]]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return meta


def make_out_paths(out, stamp=True):
    """生成带时间戳的三个输出路径；同秒重复时自动加序号，避免多轮采集互相覆盖。"""
    out_path = os.path.abspath(out)
    if stamp:
        stem, ext = os.path.splitext(out_path)
        ts = time.strftime("%Y%m%d_%H%M%S")
        candidate = "%s_%s%s" % (stem, ts, ext)
        n = 2
        while os.path.exists(candidate):
            candidate = "%s_%s_%d%s" % (stem, ts, n, ext)
            n += 1
        out_path = candidate
    stem, _ = os.path.splitext(out_path)
    return out_path, stem + ".meta.jsonl", stem + ".clean.jsonl"


def main():
    global GOAL_VALUE
    parser = argparse.ArgumentParser(description="点击靶游戏 + 鼠标轨迹采集")
    parser.add_argument("--out", default=os.path.join(_HERE, "data", "game_data.jsonl"),
                        help="鼠标点流输出路径（默认写入 data/ 目录并追加时间戳）")
    parser.add_argument("--no-stamp", dest="stamp", action="store_false",
                        help="不在文件名追加时间戳，直接写入 --out 指定路径")
    parser.set_defaults(stamp=True)
    parser.add_argument("--port", type=int, default=8765, help="本地服务端口")
    parser.add_argument("--goal", type=int, default=300, help="一轮游戏需命中的靶数（默认 300）")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()
    GOAL_VALUE = args.goal

    if sys.platform != "win32":
        raise SystemExit("该采集器使用 Win32 低级鼠标钩子，仅支持 Windows。")

    out_path, meta_path, clean_path = make_out_paths(args.out, args.stamp)

    cap._origin_x, cap._origin_y = cap.user32.GetSystemMetrics(76), cap.user32.GetSystemMetrics(77)
    screen = (cap.user32.GetSystemMetrics(78), cap.user32.GetSystemMetrics(79))

    global HTTPD
    try:
        HTTPD = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as e:
        raise SystemExit("端口 %d 被占用，可用 --port 指定其他端口：%s" % (args.port, e))
    threading.Thread(target=HTTPD.serve_forever, daemon=True).start()

    cap._hook_error = None
    cap._hook_ready.clear()
    cap._events.clear()
    GAME_EVENTS.clear()
    QUIT_EVENT.clear()
    hook_thread = threading.Thread(target=cap._hook_loop, daemon=True)
    hook_thread.start()
    if not cap._hook_ready.wait(timeout=5) or cap._hook_error:
        raise OSError("安装鼠标钩子失败，错误码 %s" % cap._hook_error)

    stop_event = threading.Event()
    writer_thread = threading.Thread(
        target=cap._writer,
        args=(out_path, 400.0, 8, screen, stop_event, True),
        daemon=True,
    )
    writer_thread.start()

    url = "http://127.0.0.1:%d/" % args.port
    print("靶场已启动：%s" % url, flush=True)
    print("屏幕 %dx%d，本轮目标 %d 次命中；达到轮数后弹窗可点「开启下一轮」继续采集，"
          "点「结束并保存」导出（也可按 Enter）。" % (screen[0], screen[1], args.goal), flush=True)
    if not args.no_browser:
        webbrowser.open(url)

    def wait_enter():
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass
        QUIT_EVENT.set()

    threading.Thread(target=wait_enter, daemon=True).start()
    try:
        QUIT_EVENT.wait()
        if cap._hook_thread_id:
            cap.user32.PostThreadMessageW(cap._hook_thread_id, cap.WM_QUIT, 0, 0)
        hook_thread.join(timeout=3)
        stop_event.set()
        writer_thread.join(timeout=5)

        try:
            meta = align_and_export(out_path, clean_path)
            os.makedirs(os.path.dirname(os.path.abspath(meta_path)), exist_ok=True)
            with open(meta_path, "w", encoding="utf-8") as f:
                for m in meta:
                    f.write(json.dumps(m, ensure_ascii=False) + "\n")
            SAVE_STATUS["state"] = "done"
            SAVE_STATUS["saved"] = len(meta)
            print("采集结束：对齐 %d 轮 / 游戏上报命中 %d 轮" % (
                len(meta), len([e for e in GAME_EVENTS if e.get("type") == "hit"])), flush=True)
            print("输出：%s\n      %s\n      %s" % (out_path, meta_path, clean_path), flush=True)
            if meta:
                import statistics as st
                print("目标半径 %.1f±%.1f px | 移动距离 %.1f±%.1f px | 时长 %.3f±%.3f s | 对齐误差 %.1f ms" % (
                    st.fmean(m["radius"] for m in meta), st.pstdev(m["radius"] for m in meta),
                    st.fmean(m["distance"] for m in meta), st.pstdev(m["distance"] for m in meta),
                    st.fmean(m["duration"] for m in meta), st.pstdev(m["duration"] for m in meta),
                    st.fmean(m["align_ms"] for m in meta),
                ), flush=True)
        except Exception as e:
            traceback.print_exc()
            SAVE_STATUS["state"] = "error"
            SAVE_STATUS["error"] = "%s: %s" % (type(e).__name__, e)
            print("保存失败：%s" % SAVE_STATUS["error"], flush=True)
        time.sleep(1.5)  # 留出页面轮询 /status 的时间，再关闭服务
    finally:
        HTTPD.shutdown()
        HTTPD.server_close()


if __name__ == "__main__":
    main()
