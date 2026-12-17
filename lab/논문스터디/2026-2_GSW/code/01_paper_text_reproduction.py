"""
1차 재현: 논문 텍스트에 적힌 설정 그대로 5.1절 GSW flow (Figure 2, 보충 Figure 6)

- 목표분포 5종 × defining function 4종(Linear, Circular, Poly3, Poly5)
- GSW: L = 10 무작위 사영 (5.1절)
- max-GSW: 사영 1개, 내부 최적화 50회 · Adam lr 0.001 (11절)
- 바깥 흐름: Adam lr 0.01, 300회, 표본 300개, 초기분포 N(목표 평균, 0.25²I)
- 평가: 정확한 W2 (선형계획법), 각 조합 100회 반복 평균 ± 표준편차

실행: python 01_paper_text_reproduction.py [반복 횟수, 기본 100]
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from gsw_lib import (GSW, DATASETS, load_target, flow_independent, FIG_DIR, TAB_DIR,
                     load_checkpoint, append_checkpoint)

N_REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
N_SAMPLES, N_ITERS, EVAL_EVERY = 300, 300, 5
L_GSW, INNER_ITERS, INNER_LR, OUTER_LR = 10, 50, 1e-3, 1e-2
FUNCTIONS = [
    ("Linear", dict(ftype="linear")),
    ("Circular", dict(ftype="circular")),
    ("Poly3", dict(ftype="poly", degree=3)),
    ("Poly5", dict(ftype="poly", degree=5)),
]


def run_one(task):
    d_idx, f_idx, is_max, rep = task
    torch.set_num_threads(1)
    seed = 1000 * d_idx + rep                       # 같은 반복 번호는 모든 방법이 같은 데이터·초기값
    torch.manual_seed(seed + 10_000 * (1 + f_idx) + 500_000 * is_max)
    X = load_target(DATASETS[d_idx][0], N_SAMPLES, seed)
    rng = np.random.RandomState(seed + 1)
    Y0 = torch.tensor(rng.normal(X.mean(0).numpy(), 0.25, size=(N_SAMPLES, 2)), dtype=torch.float32)
    model = GSW(nofprojections=L_GSW, **FUNCTIONS[f_idx][1])
    _, curve = flow_independent(X, Y0, model, bool(is_max), N_ITERS, OUTER_LR,
                                INNER_ITERS, INNER_LR, eval_every=EVAL_EVERY)
    return task, curve


def main():
    t0 = time.time()
    tasks = [(d, f, m, r) for d in range(len(DATASETS)) for f in range(len(FUNCTIONS))
             for m in (0, 1) for r in range(N_REPEATS)]
    tasks.sort(key=lambda t: -t[2])                  # 오래 걸리는 max-GSW 먼저
    curves, ckpt = load_checkpoint(f"01_r{N_REPEATS}")
    todo = [t for t in tasks if t not in curves]
    print(f"전체 {len(tasks)}개 중 저장된 {len(tasks) - len(todo)}개는 건너뜀", flush=True)
    with Pool(12) as pool:
        for i, (task, curve) in enumerate(pool.imap_unordered(run_one, todo, chunksize=4)):
            curves[task] = curve
            append_checkpoint(ckpt, task, curve)
            if (i + 1) % 100 == 0:
                print(f"  {len(curves)}/{len(tasks)} 완료 ({time.time() - t0:.0f}s)", flush=True)

    iters = list(range(0, N_ITERS, EVAL_EVERY)) + [N_ITERS - 1]
    rows, fig, axes = [], *plt.subplots(len(DATASETS), 2, figsize=(10, 3.0 * len(DATASETS)))
    for d, (key, label) in enumerate(DATASETS):
        X = load_target(key, N_SAMPLES, 0)
        axes[d, 0].scatter(X[:, 0], X[:, 1], s=3, alpha=0.6)
        axes[d, 0].set_title(label, fontsize=10)
        axes[d, 0].set_xticks([]); axes[d, 0].set_yticks([])
        ax = axes[d, 1]
        for f, (fname, _) in enumerate(FUNCTIONS):
            for m, style in ((0, "-"), (1, "--")):
                arr = np.array([curves[(d, f, m, r)] for r in range(N_REPEATS)])
                mean = arr.mean(0)
                ax.plot(iters, np.log10(mean), style, color=f"C{f}",
                        label=f"{'max-GSW' if m else 'GSW'} {fname}")
                rows.append(dict(dataset=label, function=fname,
                                 method="max-GSW" if m else "GSW",
                                 final_w2_mean=arr[:, -1].mean(), final_w2_std=arr[:, -1].std()))
        ax.set_ylabel("log10 W2")
        if d == 0:
            ax.legend(fontsize=7, ncol=2)
    axes[-1, 1].set_xlabel("iteration")
    fig.suptitle(f"논문 텍스트 설정: GSW (실선, L={L_GSW}) vs max-GSW (점선, 사영 1개), {N_REPEATS}회 평균",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG_DIR / "01_paper_text_flows.png", dpi=130)

    res = pd.DataFrame(rows)
    res.to_csv(TAB_DIR / "paper_text_final_w2.csv", index=False, encoding="utf-8-sig")
    wide = res.pivot_table(index="dataset", columns=["function", "method"],
                           values="final_w2_mean", sort=False)
    print("\n최종 W2 평균 (작을수록 좋음)")
    print(wide.round(4).to_string())

    # 논문 주장 ① max-GSW가 대부분 낫다
    g = res[res.method == "GSW"].set_index(["dataset", "function"])
    mx = res[res.method == "max-GSW"].set_index(["dataset", "function"])
    gsw_win = (g.final_w2_mean < mx.final_w2_mean)
    sep = (g.final_w2_mean + g.final_w2_std < mx.final_w2_mean - mx.final_w2_std)
    print(f"\n① GSW가 max-GSW보다 나은 조합: {gsw_win.sum()}/{len(gsw_win)} "
          f"(그중 ±1σ가 겹치지 않는 것 {sep.sum()})")
    # 논문 주장 ② Poly3가 모든 데이터셋에서 GSW top-2
    for label in [l for _, l in DATASETS]:
        order = g.loc[label].final_w2_mean.sort_values()
        rank = list(order.index).index("Poly3") + 1
        print(f"② {label:13s} GSW 순위: {' < '.join(order.index)}  → Poly3 {rank}위")
    print(f"\n총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
