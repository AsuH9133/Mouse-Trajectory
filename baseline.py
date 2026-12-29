"""鼠标轨迹物理基线模型（零第三方依赖，仅标准库）。

组合 Fitts's Law（耗时）+ 最小 jerk（速度剖面）+ 曲率弯曲 + 亚运动 +
过冲修正 + 高频微抖动，作为神经网络残差学习的基线。

用法：
    python baseline.py --demo                                 # 无数据，查看基线效果
    python baseline.py --data data/game_data.jsonl --fit       # 从真人数据拟合参数（默认写 params/params.json）
    python baseline.py --data data/game_data.jsonl --fit --eval-baseline
"""
import argparse
import json
import math
import os
import random
import statistics

_HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_PARAMS = {
    "fitts_a": 0.080,           # Fitts's Law 截距（秒）
    "fitts_b": 0.130,           # Fitts's Law 斜率（秒/bit）
    "target_width": 24.0,       # 目标宽度估计（像素）
    "curve_scale": 0.035,       # 弯曲幅度 / 距离
    "overshoot_prob": 0.35,     # 出现末端过冲的概率
    "overshoot_scale": 0.035,   # 过冲幅度 / 距离
    "submovement_prob": 0.25,   # 出现两段亚运动的概率
    "tremor_px": 1.20,          # 高频微抖动标准差（像素）
}


def min_jerk(s):
    """最小 jerk 归一化位置曲线，s in [0, 1]。"""
    return 10.0 * s ** 3 - 15.0 * s ** 4 + 6.0 * s ** 5


def fitts_duration(distance, width, params):
    """Fitts's Law (Shannon 形式)：MT = a + b * log2(2D / W)，秒。"""
    bits = math.log2(max(2.0 * distance / max(width, 1.0), 2.0))
    return max(0.08, params["fitts_a"] + params["fitts_b"] * bits)


def resample(points, n=96):
    """按时间等间隔线性插值到 n 个点，返回 [(x, y, t_ms), ...]。"""
    if len(points) < 2:
        return []
    t0, t1 = points[0][2], points[-1][2]
    if t1 <= t0:
        return []
    out = []
    j = 0
    for i in range(n):
        t = t0 + (t1 - t0) * i / (n - 1)
        while j < len(points) - 2 and points[j + 1][2] < t:
            j += 1
        p0, p1 = points[j], points[j + 1]
        dt = max(p1[2] - p0[2], 1e-6)
        r = min(max((t - p0[2]) / dt, 0.0), 1.0)
        out.append((p0[0] + r * (p1[0] - p0[0]), p0[1] + r * (p1[1] - p0[1]), t))
    return out


def load_strokes(path, max_path_ratio=None):
    """从 collect.py 生成的 JSONL 读取按 sid 分组的轨迹。

    若元数据中的 screen 小于实际坐标范围（多显示器/DPI 场景），自动扩展画布，
    避免下游归一化溢出。max_path_ratio 可用于过滤来回绕圈的非单程轨迹。
    """
    groups = {}
    screen = (1920, 1080)
    min_x, min_y = 1e9, 1e9
    max_x, max_y = -1e9, -1e9
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("event") != "move":
                continue
            screen = tuple(d.get("screen", screen))
            x, y = float(d["x"]), float(d["y"])
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)
            groups.setdefault(d["sid"], []).append((x, y, float(d["t"])))
    if max_x >= 0:
        screen = (max(screen[0], int(math.ceil(max_x)) + 1),
                  max(screen[1], int(math.ceil(max_y)) + 1))
    strokes = []
    for sid in sorted(groups):
        pts = groups[sid]
        if len(pts) < 8:
            continue
        if max_path_ratio is not None:
            k = kinematics(pts)
            if k and k["path_ratio"] > max_path_ratio:
                continue
        strokes.append({"sid": sid, "points": pts, "screen": screen})
    return strokes


def kinematics(points):
    """计算一条轨迹的运动学特征，用于拟合与拟真度评估。"""
    pts = resample(points, 96)
    if len(pts) < 4:
        return {}
    n = len(pts)
    x0, y0 = pts[0][0], pts[0][1]
    x1, y1 = pts[-1][0], pts[-1][1]
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return {}
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    duration = max((pts[-1][2] - pts[0][2]) / 1000.0, 1e-4)

    path_len = 0.0
    proj_max = -1e9
    curv_max = 0.0
    vel = []
    for i in range(n):
        ox, oy = pts[i][0] - x0, pts[i][1] - y0
        proj_max = max(proj_max, ox * ux + oy * uy)
        curv_max = max(curv_max, abs(ox * px + oy * py))
        if i > 0:
            path_len += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
            dt = max((pts[i][2] - pts[i - 1][2]) / 1000.0, 1e-5)
            vel.append(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) / dt)

    acc = [(vel[i] - vel[i - 1]) / max((pts[i + 1][2] - pts[i - 1][2]) / 1000.0, 1e-5)
           for i in range(1, len(vel))]
    jerk = [(acc[i] - acc[i - 1]) / max((pts[i + 2][2] - pts[i][2]) / 1000.0, 1e-5)
            for i in range(1, len(acc))]

    peak_idx = max(range(len(vel)), key=vel.__getitem__)
    # 二阶差分估计高频抖动 σ：Δ²x / sqrt(6)
    d2 = [pts[i - 1][0] - 2 * pts[i][0] + pts[i + 1][0] for i in range(1, n - 1)]
    d2 += [pts[i - 1][1] - 2 * pts[i][1] + pts[i + 1][1] for i in range(1, n - 1)]
    tremor = statistics.pstdev(d2) / math.sqrt(6.0) if len(d2) > 2 else 0.0

    return {
        "duration": duration,
        "distance": dist,
        "path_ratio": path_len / dist,
        "peak_velocity": max(vel),
        "peak_velocity_pos": peak_idx / max(len(vel) - 1, 1),
        "mean_abs_jerk": statistics.fmean(abs(j) for j in jerk) if jerk else 0.0,
        "overshoot": max(0.0, (proj_max - dist) / dist),
        "curvature": curv_max / dist,
        "tremor_px": tremor,
    }


def generate(start, end, params, rng=None, width=None, duration=None, n=96):
    """生成一条从 start 到 end 的拟人轨迹，返回 [(x, y, t_ms), ...]。"""
    rng = rng or random.Random()
    x0, y0 = start
    x1, y1 = end
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return [(x0, y0, 0.0)] * n
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    width = width if width is not None else params["target_width"]
    duration = duration if duration is not None else fitts_duration(dist, width, params) * rng.uniform(0.92, 1.08)

    curve_amp = rng.gauss(0.0, params["curve_scale"] * dist)
    do_overshoot = rng.random() < params["overshoot_prob"]
    overshoot_amp = abs(rng.gauss(0.0, params["overshoot_scale"] * dist)) if do_overshoot else 0.0
    do_sub = rng.random() < params["submovement_prob"]
    split = rng.uniform(0.55, 0.75) if do_sub else 1.0

    raw = []
    for i in range(n):
        s = i / (n - 1)
        if do_sub:
            along = (split * min_jerk(s / split)) if s <= split else (
                split + (1.0 - split) * min_jerk((s - split) / (1.0 - split))
            )
        else:
            along = min_jerk(s)
        bump = 0.0
        if do_overshoot and s >= 0.60:
            u = (s - 0.60) / 0.40
            bump = overshoot_amp * math.sin(2.0 * math.pi * u) * math.sin(math.pi * u)
        perp = curve_amp * math.sin(math.pi * s) * (1.0 - 0.25 * math.cos(2.0 * math.pi * s))
        along_px = along * dist + bump
        x = x0 + ux * along_px + px * perp
        y = y0 + uy * along_px + py * perp
        fade = math.sin(math.pi * s) ** 0.5
        x += rng.gauss(0.0, params["tremor_px"]) * fade
        y += rng.gauss(0.0, params["tremor_px"]) * fade
        raw.append((x, y, duration * 1000.0 * s))

    # 一次 3 点滑动平均，保留微抖动但去掉孤立尖峰
    smoothed = []
    for i in range(n):
        if 0 < i < n - 1:
            x = 0.25 * raw[i - 1][0] + 0.5 * raw[i][0] + 0.25 * raw[i + 1][0]
            y = 0.25 * raw[i - 1][1] + 0.5 * raw[i][1] + 0.25 * raw[i + 1][1]
        else:
            x, y = raw[i][0], raw[i][1]
        smoothed.append((x, y, raw[i][2]))
    # 精确锁定端点
    smoothed[0] = (x0, y0, 0.0)
    smoothed[-1] = (x1, y1, duration * 1000.0)
    return smoothed


def fit_params(strokes, width=24.0):
    """用最小二乘拟合 Fitts's Law，并估计曲率/过冲/抖动参数。"""
    xs, ys, feats = [], [], []
    for st in strokes:
        pts = st["points"]
        k = kinematics(pts)
        if not k or k["distance"] < 20.0:
            continue
        xs.append(math.log2(max(2.0 * k["distance"] / width, 2.0)))
        ys.append(k["duration"])
        feats.append(k)
    if len(xs) < 5:
        return dict(DEFAULT_PARAMS)
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom > 1e-6 else DEFAULT_PARAMS["fitts_b"]
    a = my - b * mx
    return {
        "fitts_a": round(max(a, 0.02), 4),
        "fitts_b": round(max(b, 0.02), 4),
        "target_width": width,
        "curve_scale": round(statistics.fmean(f["curvature"] for f in feats), 4),
        "overshoot_prob": round(sum(1 for f in feats if f["overshoot"] > 0.005) / len(feats), 4),
        "overshoot_scale": round(statistics.fmean([f["overshoot"] for f in feats if f["overshoot"] > 0.005] or [0.03]), 4),
        "submovement_prob": DEFAULT_PARAMS["submovement_prob"],
        "tremor_px": round(statistics.fmean(f["tremor_px"] for f in feats), 4),
        "n_strokes": len(feats),
    }


def compare(real_strokes, fake_strokes):
    """对比真人轨迹与生成轨迹的运动学分布。"""
    keys = ["duration", "path_ratio", "peak_velocity_pos", "mean_abs_jerk", "overshoot", "curvature", "tremor_px"]
    r = [kinematics(s["points"] if isinstance(s, dict) else s) for s in real_strokes]
    g = [kinematics(s["points"] if isinstance(s, dict) else s) for s in fake_strokes]
    r = [k for k in r if k]
    g = [k for k in g if k]
    print("%-20s %14s %14s" % ("metric", "real (mean±sd)", "gen (mean±sd)"))
    for key in keys:
        rv = [k[key] for k in r]
        gv = [k[key] for k in g]
        if rv and gv:
            print("%-20s %14s %14s" % (
                key,
                "%.3f±%.3f" % (statistics.fmean(rv), statistics.pstdev(rv)),
                "%.3f±%.3f" % (statistics.fmean(gv), statistics.pstdev(gv)),
            ))


def main():
    parser = argparse.ArgumentParser(description="鼠标轨迹物理基线")
    parser.add_argument("--data", help="collect.py 采集的 JSONL")
    parser.add_argument("--fit", action="store_true", help="拟合真人参数")
    parser.add_argument("--width", type=float, default=24.0, help="目标宽度（像素）")
    parser.add_argument("--params-out", default=os.path.join(_HERE, "params", "params.json"),
                        help="拟合参数输出路径（默认写入 params/ 目录）")
    parser.add_argument("--eval-baseline", action="store_true", help="生成同起终点轨迹并对比运动学")
    parser.add_argument("--demo", action="store_true", help="无数据时演示生成一条轨迹")
    args = parser.parse_args()

    params = dict(DEFAULT_PARAMS)
    strokes = load_strokes(args.data) if args.data else []
    if args.data:
        print("载入 %d 条轨迹" % len(strokes))
    if args.fit and strokes:
        params = fit_params(strokes, args.width)
        os.makedirs(os.path.dirname(os.path.abspath(args.params_out)), exist_ok=True)
        with open(args.params_out, "w", encoding="utf-8") as f:
            json.dump(params, f, ensure_ascii=False, indent=2)
        print("拟合参数：", json.dumps(params, ensure_ascii=False))

    if args.demo:
        rng = random.Random(42)
        traj = generate((240, 300), (1420, 760), params, rng)
        print("演示轨迹：%d 个点，时长 %.3f 秒" % (len(traj), traj[-1][2] / 1000.0))
        print("运动学：", json.dumps(kinematics(traj), ensure_ascii=False, indent=2))

    if args.eval_baseline and strokes:
        rng = random.Random(0)
        fake = [generate((s["points"][0][0], s["points"][0][1]),
                         (s["points"][-1][0], s["points"][-1][1]),
                         params, rng, width=args.width,
                         duration=(s["points"][-1][2] - s["points"][0][2]) / 1000.0)
                for s in strokes]
        compare(strokes, fake)


if __name__ == "__main__":
    main()
