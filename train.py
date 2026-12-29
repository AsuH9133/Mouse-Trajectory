"""鼠标轨迹残差生成模型训练脚本（PyTorch，CPU 可跑）。

路线：物理基线（Fitts + 最小 jerk）给出基础轨迹，CVAE 学习
「真人轨迹 - 物理基线」的残差分布；推理时从潜变量先验采样 z，
同一对起终点可生成多条不同的拟人轨迹，保留真人应有的随机性。

安装依赖：
    pip install torch numpy

用法：
    python baseline.py --data data/game_data.jsonl --fit
    python train.py --epochs 60   # 默认读 data/game_data_all.clean.jsonl、params/params_game.json，导出 models/model.pt

推理示例见文件末尾 generate_trajectory() 与 __main__ 的 --demo 分支。
"""
import argparse
from contextlib import nullcontext
import json
import logging
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import baseline as bl

LOG = logging.getLogger("traj")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def amp_context(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


class TrajectoryDataset(Dataset):
    """将采集的单条 stroke 转为 (基线序列, 条件, 残差标签)。"""

    def __init__(self, strokes, params, n_points=96, split="train", seed=42):
        self.items = []
        self.n_points = n_points
        rng = random.Random(seed)
        order = list(strokes)
        rng.shuffle(order)
        n = len(order)
        n_val = max(1, int(round(n * 0.1)))
        n_test = max(1, int(round(n * 0.1)))
        if split == "train":
            chosen = order[:max(1, n - n_val - n_test)]
        elif split == "val":
            chosen = order[max(1, n - n_val - n_test):max(1, n - n_test)]
        else:
            chosen = order[max(1, n - n_test):]

        for st in chosen:
            pts = bl.resample(st["points"], n_points)
            if len(pts) < n_points:
                continue
            sw, sh = st["screen"]
            diag = math.hypot(sw, sh)
            sx, sy = pts[0][0], pts[0][1]
            ex, ey = pts[-1][0], pts[-1][1]
            duration = max((pts[-1][2] - pts[0][2]) / 1000.0, 0.05)
            if math.hypot(ex - sx, ey - sy) < 20.0:
                continue
            # 每条轨迹使用固定随机种子，保证同一真值对应同一基线
            base_pts = bl.generate(
                (sx, sy), (ex, ey), params,
                rng=random.Random(int(st["sid"]) * 1009 + 7),
                width=params["target_width"], duration=duration, n=n_points,
            )
            base_arr = np.array([(p[0] / sw - 0.5, p[1] / sh - 0.5) for p in base_pts], dtype=np.float32)
            res_arr = np.array([((p[0] - b[0]) / diag, (p[1] - b[1]) / diag)
                                for p, b in zip(pts, base_pts)], dtype=np.float32)
            cond = np.array([
                sx / sw - 0.5, sy / sh - 0.5, ex / sw - 0.5, ey / sh - 0.5,
                (ex - sx) / diag, (ey - sy) / diag,
                math.hypot(ex - sx, ey - sy) / diag, duration,
            ], dtype=np.float32)
            self.items.append((
                torch.from_numpy(base_arr.transpose(1, 0)),  # (2, N)
                torch.from_numpy(cond),                      # (8,)
                torch.from_numpy(res_arr.transpose(1, 0)),   # (2, N)
                (float(sw), float(sh), float(diag)),
            ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class DilatedResBlock(nn.Module):
    def __init__(self, channels, dilation, dropout=0.1):
        super().__init__()
        self.pad = 4 * dilation  # kernel=5 的因果卷积：左侧补 4*d 才能保持长度不变
        self.conv = nn.Conv1d(channels, channels, kernel_size=5, dilation=dilation)
        self.norm = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        h = F.pad(x, (self.pad, 0))
        h = F.gelu(self.norm(self.conv(h)))
        return self.skip(x) + self.drop(h)


class ResidualTCN(nn.Module):
    """输入物理基线、条件与潜变量 z，输出归一化残差序列 (B, 2, N)。"""

    def __init__(self, cond_dim=8, channels=64, n_points=96, dropout=0.1, latent_dim=8):
        super().__init__()
        self.n_points = n_points
        self.latent_dim = latent_dim
        self.stem = nn.Conv1d(2 + cond_dim + latent_dim, channels, kernel_size=1)
        self.blocks = nn.ModuleList([
            DilatedResBlock(channels, d, dropout) for d in (1, 2, 4, 8, 16)
        ])
        self.head = nn.Conv1d(channels, 2, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, base, cond, z=None):
        c = cond.unsqueeze(-1).expand(-1, -1, base.size(-1))
        if z is None:
            z = torch.zeros(base.size(0), self.latent_dim, device=base.device, dtype=base.dtype)
        zv = z.unsqueeze(-1).expand(-1, -1, base.size(-1))
        h = self.stem(torch.cat([base, c, zv], dim=1))
        for block in self.blocks:
            h = block(h)
        return self.head(h)


class LatentEncoder(nn.Module):
    """CVAE 编码器：由 (基线, 条件, 真人残差) 推断潜变量后验 q(z|x)。"""

    def __init__(self, cond_dim=8, channels=64, latent_dim=8):
        super().__init__()
        self.latent_dim = latent_dim
        self.stem = nn.Conv1d(4 + cond_dim, channels, kernel_size=1)
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.GroupNorm(8, channels), nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.GroupNorm(8, channels), nn.GELU(),
        )
        self.head = nn.Conv1d(channels, 2 * latent_dim, kernel_size=1)
        # 打破零初始化对称鞍点：让后验从第一轮就携带样本信息，避免 z 被解码器忽略
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[latent_dim:] = -1.0  # logvar 初始 -1，σ≈0.6

    def forward(self, base, cond, target_res):
        c = cond.unsqueeze(-1).expand(-1, -1, base.size(-1))
        h = self.stem(torch.cat([base, c, target_res], dim=1))
        h = self.net(h).mean(dim=-1)
        mu_lv = self.head(h.unsqueeze(-1)).squeeze(-1)
        return mu_lv[:, :self.latent_dim], mu_lv[:, self.latent_dim:]


def soft_peak_pos(vel_norm, beta=25.0):
    """可微的峰速相对位置：用 softmax 加权时间近似 argmax(|v|)/N。"""
    t = torch.linspace(0.0, 1.0, vel_norm.size(-1), device=vel_norm.device, dtype=vel_norm.dtype)
    w = torch.softmax(beta * (vel_norm - vel_norm.max(dim=-1, keepdim=True).values), dim=-1)
    return (w * t).sum(dim=-1)


def trajectory_loss(pred_res, target_res, base):
    pred = base + pred_res
    target = base + target_res
    pos = F.huber_loss(pred_res, target_res, delta=0.01)
    vp, vt = pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1]
    vel = F.huber_loss(vp, vt, delta=0.01)
    ap, at = vp[..., 1:] - vp[..., :-1], vt[..., 1:] - vt[..., :-1]
    acc = F.huber_loss(ap, at, delta=0.005)
    end = F.mse_loss(pred[..., -1], target[..., -1])
    # 校准峰速位置（真人约 0.19，由残差把最小 jerk 基线的峰速前移到合适位置）
    pvp = F.mse_loss(soft_peak_pos(vp.norm(dim=1)), soft_peak_pos(vt.norm(dim=1)))
    # 轻度抑制高频伪影与绕行；过强会把真人的加加速度与微抖动一并抹平
    reg_res = 0.005 * pred_res.pow(2).mean()
    reg_smooth = 0.35 * (pred_res[..., 2:] - 2 * pred_res[..., 1:-1] + pred_res[..., :-2]).pow(2).mean()
    path_excess = (vp.norm(dim=1).sum(dim=-1) - vt.norm(dim=1).sum(dim=-1)).mean()
    reg_path = 0.002 * F.relu(path_excess)
    return pos + 0.5 * vel + 0.25 * acc + 2.0 * end + 0.02 * pvp + reg_res + reg_smooth + reg_path


def _feature_vector(points):
    k = bl.kinematics(points)
    if not k:
        return [0.0] * 8
    return [
        math.log1p(k["duration"]), k["path_ratio"], k["peak_velocity_pos"],
        math.log1p(k["mean_abs_jerk"]), k["overshoot"], k["curvature"],
        math.log1p(k["tremor_px"]), math.log1p(k["peak_velocity"] / max(k["distance"], 1.0)),
    ]


def roc_auc(labels, scores):
    """秩和法计算 AUC，不依赖 sklearn。"""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    pairs = sorted(zip(scores, labels))
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def discriminator_auc(real_tracks, fake_tracks, device, cv_folds=5, seed=42):
    """轻量运动学判别器 AUC；越接近 0.5 表示生成轨迹越难与真人区分。

    默认 5 折交叉验证：判别器只在训练折上拟合、在留出折上打分，避免
    小样本下「同一批数据既训练又评估」把 AUC 虚高到 0.7~0.9。
    cv_folds=1 可退回同数据评估（仅作对照）。
    """
    x = np.array([_feature_vector(t) for t in real_tracks] +
                 [_feature_vector(t) for t in fake_tracks], dtype=np.float32)
    y = np.array([1] * len(real_tracks) + [0] * len(fake_tracks), dtype=np.float32)
    mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-6
    x = (x - mu) / sd
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y).to(device)
    folds = [np.arange(len(y))] if cv_folds <= 1 else [
        np.random.RandomState(seed).permutation(len(y))[f::cv_folds]
        for f in range(cv_folds)
    ]
    aucs = []
    with torch.enable_grad():  # evaluate() 处于 no_grad 下，判别器训练需显式开启梯度
        for te in folds:
            tr = np.setdiff1d(np.arange(len(y)), te) if cv_folds > 1 else np.arange(len(y))
            model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.GELU(), nn.Linear(16, 1)).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=0.01)
            for _ in range(250):
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(model(xt[tr]).squeeze(-1), yt[tr])
                loss.backward()
                opt.step()
            with torch.no_grad():
                probs = torch.sigmoid(model(xt[te]).squeeze(-1)).cpu().numpy().tolist()
            aucs.append(roc_auc([int(v) for v in y[te].tolist()], probs))
    return float(np.mean(aucs))


def to_pixel_tracks(base_batch, res_batch, cond_batch, screens, n_points):
    tracks = []
    for b, r, c, (sw, sh, diag) in zip(base_batch, res_batch, cond_batch, screens):
        duration_ms = max(c[7].item(), 0.05) * 1000.0
        pts = []
        for i in range(n_points):
            # 与 TrajectoryDataset 编码严格互逆：base 按 sw/sh 归一化，残差按 diag 归一化
            x = (b[0, i].item() + 0.5) * sw + r[0, i].item() * diag
            y = (b[1, i].item() + 0.5) * sh + r[1, i].item() * diag
            pts.append((x, y, duration_ms * i / (n_points - 1)))
        tracks.append(pts)
    return tracks


def _as_screen_list(screens):
    """DataLoader 对 tuple 字段会 collate 成 3 个张量的元组，还原为 (sw, sh, diag) 列表。"""
    if isinstance(screens, (tuple, list)) and len(screens) == 3 and torch.is_tensor(screens[0]):
        return list(zip(screens[0].tolist(), screens[1].tolist(), screens[2].tolist()))
    return list(screens)


def anchor_endpoint(pred_res, base, goal_norm, screens):
    """起终点是给定条件：起点残差归零、终点线性回补，使轨迹精确连接起终点。"""
    dtype = pred_res.dtype
    w = torch.linspace(0.0, 1.0, pred_res.size(-1), dtype=dtype, device=pred_res.device).view(1, 1, -1)
    pred_res = pred_res - pred_res[..., :1] * (1.0 - w)
    sw = torch.tensor([s[0] for s in screens], dtype=dtype, device=pred_res.device).unsqueeze(-1)
    sh = torch.tensor([s[1] for s in screens], dtype=dtype, device=pred_res.device).unsqueeze(-1)
    diag = torch.tensor([s[2] for s in screens], dtype=dtype, device=pred_res.device).unsqueeze(-1)
    goal = goal_norm.to(pred_res.device)
    want_x = (goal[:, 0:1] - base[:, 0, -1:]) * sw / diag
    want_y = (goal[:, 1:2] - base[:, 1, -1:]) * sh / diag
    delta = torch.cat([want_x, want_y], dim=1) - pred_res[..., -1]
    return pred_res + delta.unsqueeze(-1) * w


def clamp_monotonic_projection(pts):
    """点击任务物理约束：沿主轴投影单调推进且不超过终点，避免越靶回拉。"""
    x0, y0 = pts[0][0], pts[0][1]
    x1, y1 = pts[-1][0], pts[-1][1]
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return pts
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    projs, perps = [], []
    for x, y, tm in pts:
        ox, oy = x - x0, y - y0
        projs.append(ox * ux + oy * uy)
        perps.append(ox * px + oy * py)
    for i in range(len(projs) - 2, -1, -1):
        if projs[i] > projs[i + 1]:
            projs[i] = projs[i + 1]
    for i in range(1, len(projs)):
        if projs[i] < projs[i - 1]:
            projs[i] = projs[i - 1]
    return [(x0 + ux * a + px * b, y0 + uy * a + py * b, tm)
            for a, b, (_, _, tm) in zip(projs, perps, pts)]


@torch.no_grad()
def evaluate(model, loader, params, device, n_points, with_auc=False):
    model.eval()
    rmse, end_err_px = [], []
    reals, fakes, diversity = [], [], []
    for base, cond, target, screens in loader:
        screens = _as_screen_list(screens)
        base, cond, target = base.to(device), cond.to(device), target.to(device)
        with amp_context(device):
            pred = model(base, cond)  # z=0：条件均值，与旧版 val_rmse 可比
        rmse.append(F.mse_loss(pred, target).sqrt().item())
        err = (pred[..., -1] - target[..., -1]).norm(dim=-1).cpu()
        end_err_px.extend(err[i].item() * screens[i][2] for i in range(err.numel()))
        if with_auc:
            goal = base[..., -1] + target[..., -1]  # 真实终点（归一化坐标）
            reals.extend(to_pixel_tracks(base.cpu(), target.cpu(), cond.cpu(), screens, n_points))
            mids = []
            for j in range(3):
                z = torch.randn(base.size(0), model.latent_dim, device=device)
                with amp_context(device):
                    pz = model(base, cond, z)
                pa = anchor_endpoint(pz, base, goal, screens)
                tr = to_pixel_tracks(base.cpu(), pa.cpu(), cond.cpu(), screens, n_points)
                if j == 0:
                    fakes.extend(clamp_monotonic_projection(p) for p in tr)
                mids.append([(p[n_points // 2][0], p[n_points // 2][1]) for p in tr])
            for b in range(base.size(0)):
                pts = [mids[j][b] for j in range(3)]
                cx = sum(p[0] for p in pts) / 3.0
                cy = sum(p[1] for p in pts) / 3.0
                diversity.append(math.sqrt(sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 for p in pts) / 3.0))
    out = {
        "residual_rmse_norm": float(np.mean(rmse)),
        "endpoint_err_px": float(np.mean(end_err_px)),
    }
    if with_auc and reals and fakes:
        out["discriminator_auc"] = discriminator_auc(reals, fakes, device)
        out["sample_diversity_px"] = round(float(np.mean(diversity)), 2)
    return out


@torch.no_grad()
def generate_trajectory(model, params, start, end, screen, width=None, duration=None,
                        n_points=96, device="cpu", z=None, seed=None, duration_scale=1.0):
    """推理接口：给定起终点，采样潜变量 z 生成 [(x, y, t_ms), ...]。"""
    model.eval()
    device = torch.device(device)
    sw, sh = screen
    diag = math.hypot(sw, sh)
    width = width or params["target_width"]
    if duration is None:
        duration = bl.fitts_duration(math.hypot(end[0] - start[0], end[1] - start[1]), width, params) * duration_scale
    base_pts = bl.generate(start, end, params, rng=random.Random(2026),
                           width=width, duration=duration, n=n_points)
    base = torch.tensor([(p[0] / sw - 0.5, p[1] / sh - 0.5) for p in base_pts],
                        dtype=torch.float32).transpose(1, 0).unsqueeze(0).to(device)
    cond = torch.tensor([[
        start[0] / sw - 0.5, start[1] / sh - 0.5, end[0] / sw - 0.5, end[1] / sh - 0.5,
        (end[0] - start[0]) / diag, (end[1] - start[1]) / diag,
        math.hypot(end[0] - start[0], end[1] - start[1]) / diag, duration,
    ]], dtype=torch.float32).to(device)
    if z is None:
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        z = torch.randn(1, model.latent_dim, generator=gen)
    else:
        z = torch.as_tensor(z, dtype=torch.float32).reshape(1, model.latent_dim)
    with amp_context(device):
        res = model(base, cond, z.to(device))
    goal = torch.tensor([[end[0] / sw - 0.5, end[1] / sh - 0.5]], dtype=torch.float32, device=device)
    res = anchor_endpoint(res, base, goal, [(float(sw), float(sh), float(diag))]).cpu()[0]
    base = base[0].cpu()
    pts = [(round((base[0, i].item() + 0.5) * sw + res[0, i].item() * diag, 2),
            round((base[1, i].item() + 0.5) * sh + res[1, i].item() * diag, 2),
            round(duration * 1000.0 * i / (n_points - 1), 2)) for i in range(n_points)]
    return clamp_monotonic_projection(pts)


class ConditionalResidualSampler:
    """按条件相似度采样「真人相对模型均值的偏离」，为确定性均值注入真实随机性。

    预训练阶段把每条真人轨迹减去同一条件下的模型均值，得到残差扰动库；
    推理时检索距离/方向/时长最接近的 top-K 扰动，旋转缩放对齐到新条件后叠加。
    相比端到端 CVAE，小样本下不会后验塌缩，且扰动的运动学分布直接来自真人。
    """

    def __init__(self, model, params, strokes, screen, n_points=96, k=12, temperature=0.12):
        self.k = k
        self.temperature = temperature
        self.n_points = n_points
        self.screen = screen
        self.model = model
        self.params = params
        self.z0 = torch.zeros(1, model.latent_dim)
        self.items = []
        for s in strokes:
            pts = bl.resample(s["points"], n_points)
            if len(pts) < n_points:
                continue
            x0, y0, _ = pts[0]
            x1, y1, _ = pts[-1]
            dist = math.hypot(x1 - x0, y1 - y0)
            dur = max((pts[-1][2] - pts[0][2]) / 1000.0, 0.05)
            if dist < 40.0 or dur > 2.5:
                continue
            mu = generate_trajectory(model, params, (x0, y0), (x1, y1), screen,
                                     duration=dur, n_points=n_points, z=self.z0)
            delta = [(p[0] - q[0], p[1] - q[1]) for p, q in zip(pts, mu)]
            self.items.append({
                "delta": delta,
                "dist": dist,
                "angle": math.atan2(y1 - y0, x1 - x0),
                "dur": dur,
                "ux": (x1 - x0) / dist, "uy": (y1 - y0) / dist,
            })

    def sample(self, start, end, duration, amp=1.0):
        """返回与均值轨迹同长度的扰动 [(dx, dy), ...]，起终点为零。"""
        if not self.items:
            return [(0.0, 0.0)] * self.n_points
        dx, dy = end[0] - start[0], end[1] - start[1]
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            return [(0.0, 0.0)] * self.n_points
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        ang = math.atan2(dy, dx)
        scored = []
        for h in self.items:
            d_log = abs(math.log(max(h["dist"], 1.0) / dist))
            da = abs((h["angle"] - ang + math.pi) % (2 * math.pi) - math.pi)
            dt = abs(math.log(max(h["dur"], 1.0) / max(duration, 1.0)))
            scored.append((1.2 * d_log + 0.8 * da + 0.35 * dt, h))
        scored.sort(key=lambda z: z[0])
        top = scored[:min(self.k, len(scored))]
        c0 = top[0][0]
        weights = np.array([math.exp(-(c - c0) / self.temperature) for c, _ in top], dtype=np.float64)
        weights /= weights.sum()
        h = top[np.random.choice(len(top), p=weights)][1]
        ratio = dist / h["dist"]
        hpx, hpy = -h["uy"], h["ux"]
        out = []
        for ddx, ddy in h["delta"]:
            along = (ddx * h["ux"] + ddy * h["uy"]) * ratio
            perp = (ddx * hpx + ddy * hpy) * ratio
            out.append((along * ux + perp * px, along * uy + perp * py))
        # 去掉首尾残差并线性归零，保证起终点严格锚定
        d0x, d0y = out[0]
        d1x, d1y = out[-1]
        for i in range(self.n_points):
            w = i / (self.n_points - 1)
            out[i] = ((out[i][0] - d0x * (1 - w) - d1x * w) * amp,
                      (out[i][1] - d0y * (1 - w) - d1y * w) * amp)
        out[0] = (0.0, 0.0)
        out[-1] = (0.0, 0.0)
        return out


@torch.no_grad()
def generate_sampled_trajectory(model, sampler, params, start, end, screen, width=None,
                                duration=None, n_points=96, device="cpu", amp=1.0):
    """先取模型均值轨迹，再叠加一条条件匹配的真人残差扰动。"""
    mu = generate_trajectory(model, params, start, end, screen, width=width,
                             duration=duration, n_points=n_points, device=device,
                             z=torch.zeros(1, model.latent_dim))
    dur = max((mu[-1][2] - mu[0][2]) / 1000.0, 0.05)
    delta = sampler.sample(start, end, dur, amp=amp)
    pts = [(mu[i][0] + delta[i][0], mu[i][1] + delta[i][1], mu[i][2])
           for i in range(n_points)]
    pts[0], pts[-1] = mu[0], mu[-1]
    return clamp_monotonic_projection(pts)


def main():
    parser = argparse.ArgumentParser(description="训练鼠标轨迹残差 TCN 模型")
    parser.add_argument("--data", default=os.path.join(_HERE, "data", "game_data_all.clean.jsonl"),
                        help="训练用 JSONL（默认 data/game_data_all.clean.jsonl）")
    parser.add_argument("--params", default=os.path.join(_HERE, "params", "params_game.json"),
                        help="baseline.py 拟合的参数文件（默认 params/params_game.json）")
    parser.add_argument("--out", default=os.path.join(_HERE, "models", "model.pt"),
                        help="最终模型导出路径（默认 models/model.pt）")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=10, help="早停轮数")
    parser.add_argument("--n-points", type=int, default=96)
    parser.add_argument("--latent-dim", type=int, default=8, help="CVAE 潜变量维度")
    parser.add_argument("--kl-weight", type=float, default=0.15, help="KL 散度权重（越小多样性越强）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--max-path-ratio", type=float, default=2.5,
                        help="过滤路径长度/直线距离超该值的绕圈轨迹")
    parser.add_argument("--demo", action="store_true", help="只导出并演示推理，不训练")
    parser.add_argument("--eval-sampler", action="store_true", help="评估条件残差采样器，不训练")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    set_seed(args.seed)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info("device=%s", device)

    if os.path.exists(args.params):
        with open(args.params, "r", encoding="utf-8") as f:
            params = json.load(f)
    else:
        params = dict(bl.DEFAULT_PARAMS)
        LOG.warning("未找到 %s，使用默认物理参数；建议先运行 baseline.py --fit", args.params)

    if args.eval_sampler:
        ckpt = torch.load(args.out, map_location=device, weights_only=False)
        model = ResidualTCN(n_points=ckpt["config"]["n_points"],
                            latent_dim=ckpt.get("latent_dim", 8)).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        strokes = bl.load_strokes(args.data, max_path_ratio=args.max_path_ratio)
        order = list(strokes)
        random.Random(args.seed).shuffle(order)
        test = order[:max(1, int(round(len(order) * 0.1)))]
        lib = order[len(test):]  # 扰动库严格排除测试集，避免自引用泄漏
        screen = strokes[0]["screen"]
        t0 = time.time()
        sampler = ConditionalResidualSampler(model, params, lib, screen, args.n_points)
        LOG.info("残差扰动库 %d 条（已排除 %d 条测试集），构建耗时 %.1fs",
                 len(sampler.items), len(test), time.time() - t0)
        reals, fakes, diversity = [], [], []
        for s in test:
            pts = bl.resample(s["points"], args.n_points)
            if len(pts) < args.n_points:
                continue
            start, end = (pts[0][0], pts[0][1]), (pts[-1][0], pts[-1][1])
            dur = max((pts[-1][2] - pts[0][2]) / 1000.0, 0.05)
            reals.append(pts)
            mids = []
            for j in range(3):
                g = generate_sampled_trajectory(model, sampler, params, start, end,
                                                screen, duration=dur,
                                                n_points=args.n_points, device=device)
                if j == 0:
                    fakes.append(g)
                mids.append((g[args.n_points // 2][0], g[args.n_points // 2][1]))
            pts3 = mids
            cx = sum(p[0] for p in pts3) / 3.0
            cy = sum(p[1] for p in pts3) / 3.0
            diversity.append(math.sqrt(sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 for p in pts3) / 3.0))
        auc = discriminator_auc(reals, fakes, device)
        auc_in = discriminator_auc(reals, fakes, device, cv_folds=1)
        LOG.info("采样器测试（无泄漏）：5折CV AUC=%.3f | 同数据AUC=%.3f | 多样性=%.1f px | 样本=%d",
                 auc, auc_in, float(np.mean(diversity)), len(reals))
        for key in ("peak_velocity_pos", "path_ratio", "tremor_px", "mean_abs_jerk", "curvature"):
            a = np.median([bl.kinematics(p)[key] for p in reals])
            b = np.median([bl.kinematics(p)[key] for p in fakes])
            LOG.info("  %-18s real=%12.4f  gen=%12.4f  ratio=%.2f", key, a, b, b / max(a, 1e-9))
        return

    if args.demo:
        ckpt = torch.load(args.out, map_location=device, weights_only=False)
        model = ResidualTCN(n_points=ckpt["config"]["n_points"],
                            latent_dim=ckpt.get("latent_dim", 8)).to(device)
        model.load_state_dict(ckpt["state_dict"])
        trajs = [generate_trajectory(model, ckpt["params"], (240, 300), (1420, 760),
                                     screen=(1920, 1080), device=device, seed=s) for s in range(3)]
        for i, traj in enumerate(trajs):
            LOG.info("样本 %d：%d 点，运动学 %s", i, len(traj),
                     json.dumps(bl.kinematics(traj), ensure_ascii=False))
        return

    strokes = bl.load_strokes(args.data, max_path_ratio=args.max_path_ratio)
    if len(strokes) < 30:
        raise SystemExit("有效轨迹仅 %d 条，建议至少采集 500 条；当前先用 baseline.py 即可。" % len(strokes))
    LOG.info("载入 %d 条轨迹", len(strokes))

    train_ds = TrajectoryDataset(strokes, params, args.n_points, "train", args.seed)
    val_ds = TrajectoryDataset(strokes, params, args.n_points, "val", args.seed)
    test_ds = TrajectoryDataset(strokes, params, args.n_points, "test", args.seed)
    LOG.info("拆分: train=%d val=%d test=%d", len(train_ds), len(val_ds), len(test_ds))

    loader_kw = {"num_workers": 0, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, **loader_kw)

    model = ResidualTCN(n_points=args.n_points, latent_dim=args.latent_dim).to(device)
    encoder = LatentEncoder(latent_dim=args.latent_dim).to(device)
    LOG.info("解码器参数量: %d | 编码器参数量: %d",
             sum(p.numel() for p in model.parameters()),
             sum(p.numel() for p in encoder.parameters()))
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(encoder.parameters()),
                                  lr=args.lr, weight_decay=0.01)
    warmup = max(1, int(0.05 * args.epochs))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: (e + 1) / warmup if e < warmup
        else 0.5 * (1.0 + math.cos(math.pi * (e - warmup) / max(1, args.epochs - warmup)))
    )
    writer = None
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(os.path.join(out_dir, "runs", "trajectory"))
        except ImportError:
            LOG.warning("tensorboard 未安装，跳过日志写入")

    best_val = float("inf")
    bad_epochs = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        encoder.train()
        losses, kls = [], []
        beta = args.kl_weight * min(1.0, epoch / 3.0)  # 短退火，让后验尽快承载样本差异
        for base, cond, target, _ in train_loader:
            base, cond, target = base.to(device), cond.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device):
                mu, logvar = encoder(base, cond, target)
                z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
                pred = model(base, cond, z)
                kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean()
                loss = trajectory_loss(pred, target, base) + beta * kl
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(encoder.parameters()), 1.0)
            optimizer.step()
            losses.append(loss.item())
            kls.append(kl.item())
        scheduler.step()
        val = evaluate(model, val_loader, params, device, args.n_points)
        if writer:
            writer.add_scalar("loss/train", float(np.mean(losses)), epoch)
            writer.add_scalar("loss/kl", float(np.mean(kls)), epoch)
            writer.add_scalar("loss/val", val["residual_rmse_norm"], epoch)
            writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        LOG.info("epoch %3d/%d | train %.5f | kl %.4f | val_rmse %.5f | lr %.2e | %.1fs",
                 epoch, args.epochs, np.mean(losses), np.mean(kls), val["residual_rmse_norm"],
                 optimizer.param_groups[0]["lr"], time.time() - t0)
        if val["residual_rmse_norm"] < best_val - 1e-6:
            best_val = val["residual_rmse_norm"]
            bad_epochs = 0
            torch.save({"state_dict": model.state_dict(),
                        "encoder_state_dict": encoder.state_dict(),
                        "latent_dim": args.latent_dim,
                        "config": {"n_points": args.n_points},
                        "params": params, "epoch": epoch, "val_rmse": best_val}, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                LOG.info("早停：验证集连续 %d 轮无提升", args.patience)
                break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    res = evaluate(model, test_loader, params, device, args.n_points, with_auc=True)
    res["endpoint_err_px"] = round(res["endpoint_err_px"], 2)
    res["discriminator_auc"] = round(res.get("discriminator_auc", 0.5), 3)
    ckpt["test_metrics"] = res
    torch.save(ckpt, args.out)
    if writer:
        writer.close()
    LOG.info("测试集结果：%s", json.dumps(res, ensure_ascii=False))
    LOG.info("模型已导出：%s", os.path.abspath(args.out))
    LOG.info("判别器 AUC 目标接近 0.5（真人 vs 生成难以区分）；接近 1.0 表示仍可被识别")


if __name__ == "__main__":
    main()
