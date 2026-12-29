"""把 data/ 下所有 game_data_<时间戳> 采集批次合并成训练用的统一数据集。

运行：
    python merge_data.py

合并规则：
- 扫描 data/game_data_*.clean.jsonl（排除 game_data_all.*），按文件名时间戳排序；
- 每批 meta 是按轮次顺序记录的，clean 的 sid 是该批内部连续轮次号（0..n-1），
  两者按顺序一一对应；合并后统一重编号为全局连续 sid（0..N-1）；
- 输出 data/game_data_all.clean.jsonl 与 data/game_data_all.meta.jsonl。

round 字段保留各批次原值（不同批次可能重复），统计时以 sid 为唯一键。
"""
import argparse
import glob
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def batch_paths(clean_path):
    stem = clean_path[:-len(".clean.jsonl")]
    return stem + ".meta.jsonl", clean_path


def merge(clean_paths, out_clean, out_meta):
    os.makedirs(os.path.dirname(os.path.abspath(out_clean)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_meta)), exist_ok=True)
    meta_out = []
    clean_out = []
    next_sid = 0
    for clean_path in sorted(clean_paths):
        meta_path, _ = batch_paths(clean_path)
        if not os.path.exists(meta_path):
            raise SystemExit("缺少元数据文件：%s" % meta_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            metas = [json.loads(line) for line in f if line.strip()]
        rows_by_sid = {}
        with open(clean_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows_by_sid.setdefault(row["sid"], []).append(row)
        local_groups = [rows_by_sid[s] for s in sorted(rows_by_sid)]
        if len(local_groups) != len(metas):
            raise SystemExit("批次轮次不一致：%s meta=%d clean=%d"
                             % (os.path.basename(clean_path), len(metas), len(local_groups)))
        for m, rows in zip(metas, local_groups):
            meta_out.append(dict(m, sid=next_sid))
            for row in rows:
                clean_out.append(dict(row, sid=next_sid))
            next_sid += 1
        print("  %-44s %4d 轮（累计 %d）" % (os.path.basename(clean_path), len(metas), next_sid), flush=True)
    with open(out_clean, "w", encoding="utf-8") as f:
        for row in clean_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_meta, "w", encoding="utf-8") as f:
        for m in meta_out:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    return len(meta_out), len(clean_out)


def main():
    parser = argparse.ArgumentParser(description="合并所有点击靶采集批次")
    parser.add_argument("--data-dir", default=os.path.join(_HERE, "data"))
    parser.add_argument("--clean-out", default=None, help="默认 data/game_data_all.clean.jsonl")
    parser.add_argument("--meta-out", default=None, help="默认 data/game_data_all.meta.jsonl")
    args = parser.parse_args()

    clean_out = args.clean_out or os.path.join(args.data_dir, "game_data_all.clean.jsonl")
    meta_out = args.meta_out or os.path.join(args.data_dir, "game_data_all.meta.jsonl")
    paths = sorted(glob.glob(os.path.join(args.data_dir, "game_data_*.clean.jsonl")))
    paths = [p for p in paths if not os.path.basename(p).startswith("game_data_all")]
    if not paths:
        raise SystemExit("未找到任何 game_data_*.clean.jsonl 批次")
    print("合并 %d 个批次：" % len(paths), flush=True)
    n_meta, n_rows = merge(paths, clean_out, meta_out)
    print("完成：%d 轮 / %d 行 ->\n  %s\n  %s" % (n_meta, n_rows, clean_out, meta_out), flush=True)


if __name__ == "__main__":
    main()
