"""
원인 추적 (ablation): 논문 텍스트대로 구현하면 결과가 왜 반대로 나오는가

공식 코드(kimiandj/gsw, code/GSW_flows_comparison.ipynb) 설정을 기준으로 두고,
논문 텍스트와 다른 요인을 한 번에 하나씩만 논문 쪽으로 바꿔 GSW / max-GSW의 승패가
뒤집히는지 본다.

  A. 거리 계산식            sum, sqrt(Σ(x̂-ŷ)²)  (공식)  →  mean, Eq.(8)  (논문)
  B. GSW의 사영 개수 L      1  (공식)                    →  10  (논문 5.1절)
  C. 손실 누적              k번째 열이 0..k번 함수의 손실을 합산 (공식)  →  함수별 독립
  D. max-GSW 내부 최적화    250회 · lr 0.01  (공식)      →  50회 · lr 0.001  (논문 11절)

공통: Swiss Roll, 표본 1000개, 바깥 흐름 250회 · Adam lr 0.01, Linear/Poly3/Poly5,
초기분포 N(0, 0.25²I). 승패의 방향을 보는 진단이라 기본은 seed 1개이고,
인자로 seed 개수를 주면 그만큼 반복해 승패 횟수를 센다.

실행: python 02_ablation.py [seed 개수, 기본 1]
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

from gsw_lib import (GSW, load_target, w2_exact, flow_independent, flow_cumulative, TAB_DIR,
                     load_checkpoint, append_checkpoint)

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
FUNCTIONS = [("Linear", dict(ftype="linear")),
             ("Poly3", dict(ftype="poly", degree=3)),
             ("Poly5", dict(ftype="poly", degree=5))]
OFFICIAL = dict(distance_mode="sum", L_gsw=1, cumulative=True, inner_iters=250, inner_lr=1e-2)
CONFIGS = {
    "공식 코드 그대로": {},
    "A 거리식 sum→mean": dict(distance_mode="mean"),
    "B GSW L 1→10": dict(L_gsw=10),
    "C 손실 누적 제거": dict(cumulative=False),
    "D max-GSW 내부 50회·0.001": dict(inner_iters=50, inner_lr=1e-3),
}
N_SAMPLES, N_ITERS = 1000, 250


def run_one(task):
    name, is_max, seed = task
    torch.set_num_threads(1)
    cfg = {**OFFICIAL, **CONFIGS[name]}
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = load_target("swiss_roll", N_SAMPLES, seed)
    X = X - X.mean(0, keepdim=True)
    Y0 = torch.tensor(np.random.normal(0.0, 0.25, size=(N_SAMPLES, 2)), dtype=torch.float32)

    def make(j):
        return GSW(nofprojections=cfg["L_gsw"], distance_mode=cfg["distance_mode"], **FUNCTIONS[j][1])

    common = dict(is_max=bool(is_max), n_iters=N_ITERS, outer_lr=1e-2,
                  inner_iters=cfg["inner_iters"], inner_lr=cfg["inner_lr"])
    if cfg["cumulative"]:
        Ys = flow_cumulative(X, Y0, [[make(j) for j in range(k + 1)] for k in range(3)], **common)
    else:
        Ys = [flow_independent(X, Y0, make(k), **common)[0] for k in range(3)]
    return task, [w2_exact(X, Y) for Y in Ys]


def main():
    t0 = time.time()
    tasks = [(n, m, s) for n in CONFIGS for m in (1, 0) for s in range(10, 10 + N_SEEDS)]
    out, ckpt = load_checkpoint("02_ablation")
    todo = [t for t in tasks if t not in out]
    print(f"전체 {len(tasks)}개 중 저장된 {len(tasks) - len(todo)}개는 건너뜀", flush=True)
    if todo:
        with Pool(min(len(todo), 12)) as pool:
            for task, value in pool.imap_unordered(run_one, todo, chunksize=1):
                out[task] = value
                append_checkpoint(ckpt, task, value)
                print(f"  {len(out)}/{len(tasks)} 완료 ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for name in CONFIGS:
        for s in range(10, 10 + N_SEEDS):
            for k, (fname, _) in enumerate(FUNCTIONS):
                g, mx = out[(name, 0, s)][k], out[(name, 1, s)][k]
                rows.append(dict(config=name, seed=s, function=fname, gsw_w2=g, maxgsw_w2=mx,
                                 winner="GSW" if g < mx else "max-GSW"))
    res = pd.DataFrame(rows)
    res.to_csv(TAB_DIR / "ablation_swiss_roll.csv", index=False, encoding="utf-8-sig")

    print("최종 W2 (GSW / max-GSW), 승자")
    for name in CONFIGS:
        sub = res[res.config == name]
        cells = []
        for fname, _ in FUNCTIONS:
            f = sub[sub.function == fname]
            win = (f.winner == "max-GSW").sum()
            cells.append(f"{fname} {f.gsw_w2.mean():.4f}/{f.maxgsw_w2.mean():.4f} "
                         f"(max-GSW {win}/{len(f)}승)")
        print(f"  {name:22s} " + " | ".join(cells))
    print(f"\n총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
