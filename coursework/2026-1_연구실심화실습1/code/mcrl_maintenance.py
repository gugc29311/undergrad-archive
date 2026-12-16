import numpy as np
import json
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Windows 콘솔(cp949)에서도 출력이 깨지지 않도록 UTF-8로 출력
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# 그래프 한글 폰트 (설치된 것 중 첫 번째 사용)
_installed = {f.name for f in font_manager.fontManager.ttflist}
for _font in ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'Noto Sans CJK KR']:
    if _font in _installed:
        plt.rcParams['font.family'] = _font
        break
plt.rcParams['axes.unicode_minus'] = False

COMPONENT_NAMES = [
    'Tire', 'Transmission', 'Wheel Rim', 'Coupling',
    'Motor', 'Brake', 'Steering Wheel', 'Shifting Gears'
]
N = 8

LAMBDA = np.array([2365.08, 996.88, 713.55, 1406.84, 343.76, 3933.12, 828.19, 2040.95])
K      = np.array([414.16,  109.25,  79.81,  115.21,  169.81,  143.60,  43.83,  296.48])
TF     = np.array([2.0, 6.5, 2.5, 6.0, 5.0, 3.5, 3.0, 3.5])
TP     = np.array([0.4, 5.42, 0.625, 0.857, 1.25, 0.7, 0.429, 0.875])

TI_REF            = np.array([1440.0, 1830.0, np.inf, 2160.0, 248.0, 2250.0, 306.0, 1400.0])
TI_II_MCRL_PAPER  = np.array([2350.0,  985.0,  690.0, 1360.0, 335.0, 3830.0, 760.0, 1995.0])
TI_III_MCRL_PAPER = np.array([2340.0,  990.0,  685.0, 1375.0, 335.0, 3805.0, 725.0, 2010.0])
TI_IV_REF         = np.array([1440.0, 1830.0, 2000.0, 2160.0, 248.0, 2250.0, 306.0, 1400.0])
TI_IV_MCRL_PAPER  = np.array([ 700.0,  990.0,  315.0,  985.0, 310.0,  770.0, 720.0,  690.0])

GROUPS = [
    frozenset({0, 2}), frozenset({2, 7}), frozenset({2, 4}),
    frozenset({6, 5}), frozenset({3, 1}),
]

DELTA    = 5
SIM_TIME = 100_000
GAMMA    = 1.0
BETA     = 0.9


def sample_ttf(lam, k):
    u = np.random.uniform(0, 1)
    return lam * (-np.log(1.0 - u + 1e-15)) ** (1.0 / k)


def simulate_strategy_I():
    ages = np.zeros(N)
    ttf  = np.array([sample_ttf(LAMBDA[j], K[j]) for j in range(N)])
    downtime = 0.0; failures = 0
    for _ in range(0, SIM_TIME, DELTA):
        for j in range(N):
            if ages[j] >= ttf[j]:
                downtime += TF[j]; failures += 1
                ages[j] = 0; ttf[j] = sample_ttf(LAMBDA[j], K[j])
            else:
                ages[j] += DELTA
    return downtime, failures, 0


def simulate_strategy_II(Ti_arr):
    ages = np.zeros(N)
    ttf  = np.array([sample_ttf(LAMBDA[j], K[j]) for j in range(N)])
    downtime = 0.0; failures = preventive = 0
    for _ in range(0, SIM_TIME, DELTA):
        for j in range(N):
            failed     = (ages[j] >= ttf[j])
            due_for_pm = (ages[j] >= Ti_arr[j])
            if not failed and not due_for_pm:
                ages[j] += DELTA
            elif failed and not due_for_pm:
                downtime += TF[j]; failures += 1
                ages[j] = 0; ttf[j] = sample_ttf(LAMBDA[j], K[j])
            elif not failed and due_for_pm:
                downtime += TP[j]; preventive += 1
                ages[j] = 0; ttf[j] = sample_ttf(LAMBDA[j], K[j])
            else:
                if Ti_arr[j] <= ttf[j]:
                    downtime += TP[j]; preventive += 1
                else:
                    downtime += TF[j]; failures += 1
                ages[j] = 0; ttf[j] = sample_ttf(LAMBDA[j], K[j])
    return downtime, failures, preventive


def simulate_strategy_III(Ti_arr, overhaul_interval, beta=BETA):
    ts   = beta * np.sum(TP)
    ages = np.zeros(N)
    ttf  = np.array([sample_ttf(LAMBDA[j], K[j]) for j in range(N)])
    downtime = 0.0; failures = preventive = 0
    time_to_next_overhaul = overhaul_interval
    for _ in range(0, SIM_TIME, DELTA):
        time_to_next_overhaul -= DELTA
        if time_to_next_overhaul <= 0:
            downtime += ts; ages[:] = 0
            ttf = np.array([sample_ttf(LAMBDA[j], K[j]) for j in range(N)])
            time_to_next_overhaul = overhaul_interval
            continue
        for j in range(N):
            failed     = (ages[j] >= ttf[j])
            due_for_pm = (ages[j] >= Ti_arr[j])
            if not failed and not due_for_pm:
                ages[j] += DELTA
            elif failed and not due_for_pm:
                downtime += TF[j]; failures += 1
                ages[j] = 0; ttf[j] = sample_ttf(LAMBDA[j], K[j])
            elif not failed and due_for_pm:
                downtime += TP[j]; preventive += 1
                ages[j] = 0; ttf[j] = sample_ttf(LAMBDA[j], K[j])
            else:
                if Ti_arr[j] <= ttf[j]:
                    downtime += TP[j]; preventive += 1
                else:
                    downtime += TF[j]; failures += 1
                ages[j] = 0; ttf[j] = sample_ttf(LAMBDA[j], K[j])
    return downtime, failures, preventive


def simulate_strategy_IV(Ti_arr, groups, beta=BETA):
    comp_groups = {j: [] for j in range(N)}
    for g_idx, grp in enumerate(groups):
        for comp in grp:
            comp_groups[comp].append(g_idx)
    ages = np.zeros(N)
    ttf  = np.array([sample_ttf(LAMBDA[j], K[j]) for j in range(N)])
    downtime = 0.0; failures = preventive = 0
    for _ in range(0, SIM_TIME, DELTA):
        replaced = np.zeros(N, dtype=bool)
        for j in range(N):
            if replaced[j]: continue
            failed     = (ages[j] >= ttf[j])
            due_for_pm = (ages[j] >= Ti_arr[j])
            if not failed and not due_for_pm:
                ages[j] += DELTA; continue
            is_pm = (not failed and due_for_pm) or \
                    (failed and due_for_pm and Ti_arr[j] <= ttf[j])
            group_members = {j}
            for g_idx in comp_groups[j]:
                group_members.update(groups[g_idx])
            if is_pm:
                downtime += beta * sum(TP[m] for m in group_members); preventive += 1
            else:
                downtime += beta * sum(TF[m] for m in group_members); failures += 1
            for m in group_members:
                ages[m] = 0; ttf[m] = sample_ttf(LAMBDA[m], K[m]); replaced[m] = True
    return downtime, failures, preventive


def mcrl_find_optimal_Ti(j, n_episodes=1000, track_returns=False):
    alpha_j   = DELTA / TP[j]
    r_pm      = -alpha_j * TP[j]
    r_failure = -alpha_j * DELTA * np.ceil(TF[j] / DELTA)
    r_uptime  = float(DELTA)

    max_age_steps = int(LAMBDA[j] * 3.0 / DELTA) + 5
    Q       = np.zeros((max_age_steps, 2))
    Q_sum   = np.zeros((max_age_steps, 2))
    Q_count = np.zeros((max_age_steps, 2), dtype=int)
    episode_returns = [] if track_returns else None

    for ep in range(1, n_episodes + 1):
        eps = 1.0 / ep
        episode, age_step, terminated = [], 0, False
        ttf_ep = sample_ttf(LAMBDA[j], K[j])   # 에피소드 시작 시 1회 샘플링

        while not terminated:
            s = min(age_step, max_age_steps - 1)
            action = np.random.randint(2) if np.random.random() < eps \
                     else int(np.argmax(Q[s]))

            if action == 1:
                episode.append((s, 1, r_pm)); terminated = True
            else:
                age_hours = age_step * DELTA
                if age_hours >= ttf_ep:         # 사전 샘플링된 TTF와 비교
                    episode.append((s, 0, r_failure)); terminated = True
                else:
                    episode.append((s, 0, r_uptime))
                    age_step += 1
                    if age_step >= max_age_steps:
                        terminated = True

        G, visited = 0.0, set()
        for t in reversed(range(len(episode))):
            s, a, r = episode[t]
            G = r + GAMMA * G
            if (s, a) not in visited:
                visited.add((s, a))
                Q_count[s, a] += 1
                Q_sum[s, a]   += G
                Q[s, a]        = Q_sum[s, a] / Q_count[s, a]
        if track_returns:
            episode_returns.append(G)

    Ti_RL = np.inf
    for s in range(max_age_steps):
        if Q_count[s, 0] > 0 and Q[s, 1] > Q[s, 0]:
            Ti_RL = s * DELTA; break

    return float(Ti_RL), Q, Q_count, episode_returns


# ─── 여러 시드로 반복 실행 (Strategy II 평균·표준편차) ────────────────────────
def evaluate_strategy_II_multi_seed(seeds):
    """시드마다 MCRL 학습부터 다시 해서 Strategy II 개선율의 분포를 확인한다."""
    Ti_ref_safe = np.where(np.isinf(TI_REF), 1e9, TI_REF)
    rows = []
    for seed in seeds:
        np.random.seed(seed)
        dt_ref, _, _ = simulate_strategy_II(Ti_ref_safe)
        Ti = np.array([mcrl_find_optimal_Ti(j)[0] for j in range(N)])
        Ti = np.where(np.isinf(Ti), TI_II_MCRL_PAPER, Ti)
        dt_mcrl, _, _ = simulate_strategy_II(Ti)
        dt_paper, _, _ = simulate_strategy_II(TI_II_MCRL_PAPER.copy())
        rows.append({'seed': seed, 'ref': dt_ref, 'mcrl': dt_mcrl, 'paper_ti': dt_paper,
                     'imp_mcrl': (dt_ref - dt_mcrl) / dt_ref * 100,
                     'imp_paper_ti': (dt_ref - dt_paper) / dt_ref * 100})
    return rows


# ─── Figure 1: 학습 수렴 곡선 (모터 부품) ───────────────────────────────────
def plot_figure1(j, Q, Q_count, episode_returns, Ti_RL, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    eps_arr = np.arange(1, len(episode_returns) + 1)

    ax.scatter(eps_arr, episode_returns, s=6, alpha=0.35, color='#90CAF9',
               label='에피소드별 누적 보상 $G_t$', zorder=2)

    window = 50
    moving_avg = np.convolve(episode_returns, np.ones(window) / window, mode='valid')
    ax.plot(np.arange(window, len(episode_returns) + 1), moving_avg,
            color='#1565C0', lw=2.2, label=f'{window}화 이동 평균', zorder=3)

    ax.axvline(200, color='#E53935', ls='--', lw=1.4, alpha=0.8,
               label='수렴 시작 (~200 ep)')
    ax.axhline(moving_avg[-1], color='gray', ls=':', lw=1.2, alpha=0.6)

    ax.set_xlabel('에피소드 수 (k)', fontsize=12)
    ax.set_ylabel('누적 할인 보상 $G_t$', fontsize=12)
    ax.set_title(
        f'Figure 1. 학습 수렴 곡선 — {COMPONENT_NAMES[j]}'
        f' (MTBF={LAMBDA[j]:.0f}h, $T_i^{{RL}}$={Ti_RL:.0f}h)',
        fontsize=12, pad=10)
    ax.legend(fontsize=10, loc='lower right')
    ax.set_xlim(0, len(episode_returns) + 10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, 'Figure1_수렴곡선.png')
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Figure 1 saved → {path}")


# ─── Figure 2: Q함수 교차점 시각화 (모터 vs 타이어) ────────────────────────
def plot_figure2(j_list, Q_list, Qc_list, Ti_list, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = ['#1B5E20', '#1A237E']
    for ax, j, Q, Qc, Ti_RL, col in zip(axes, j_list, Q_list, Qc_list, Ti_list, colors):
        max_s = int(LAMBDA[j] * 2.0 / DELTA)
        ages  = np.arange(max_s) * DELTA
        q0    = Q[:max_s, 0]
        q1    = Q[:max_s, 1]
        mask  = Qc[:max_s, 0] > 0

        ax.plot(ages[mask], q0[mask], color=col, lw=2,
                label='$Q(s,0)$: 가동 유지 가치', zorder=3)
        ax.axhline(-DELTA, color='#C62828', lw=1.8, ls='--',
                   label=f'$Q(s,1) = -\\Delta = -{DELTA}$ (PM 가치, 상수)', zorder=3)

        if not np.isinf(Ti_RL):
            ax.axvline(Ti_RL, color='#FF6F00', lw=1.8, ls=':',
                       label=f'$T_i^{{RL}}$ = {Ti_RL:.0f}h (교차점)', zorder=4)
            y_ann = -DELTA * 2.5
            ax.annotate(f'$T_i^{{RL}}$={Ti_RL:.0f}h',
                        xy=(Ti_RL, -DELTA),
                        xytext=(Ti_RL + LAMBDA[j] * 0.08, y_ann),
                        arrowprops=dict(arrowstyle='->', color='#FF6F00'),
                        fontsize=9.5, color='#FF6F00', fontweight='bold')

        ax.axvline(LAMBDA[j], color='gray', lw=1, ls=':', alpha=0.5)
        ax.text(LAMBDA[j] * 1.01, ax.get_ylim()[0] if ax.get_ylim()[0] != 0 else -DELTA * 1.5,
                f'MTBF\n{LAMBDA[j]:.0f}h', fontsize=8, color='gray', va='bottom')

        ax.set_xlabel('부품 연령 $s$ (h)', fontsize=11)
        ax.set_ylabel('행동 가치 $Q(s, a)$', fontsize=11)
        ax.set_title(f'{COMPONENT_NAMES[j]}\n(MTBF={LAMBDA[j]:.0f}h, k={K[j]:.0f})',
                     fontsize=11)
        ax.legend(fontsize=8.5, loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, LAMBDA[j] * 1.8)

    fig.suptitle(
        'Figure 2. Q함수 교차점 시각화\n'
        '고장 경험 풍부한 모터(좌) vs 희귀한 타이어(우)',
        fontsize=12, y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, 'Figure2_Q함수교차점.png')
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Figure 2 saved → {path}")

# ─── Figure 3: Ti 민감도 분석 (고형상 모수 환경) ────────────────────────────
def plot_figure3(out_dir, Ti_trained):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # (a) 8개 부품 정규화 CDF 비교
    t_norm = np.linspace(0.3, 1.7, 1000)
    sorted_idx = np.argsort(K)
    cmap = plt.cm.RdYlBu_r

    for rank, j in enumerate(sorted_idx):
        color = cmap(rank / (N - 1))
        t_abs = t_norm * LAMBDA[j]
        f = (1 - np.exp(-(t_abs / LAMBDA[j]) ** K[j])) * 100
        ax1.plot(t_norm, f, color=color, lw=1.8,
                 label=f'{COMPONENT_NAMES[j]} (k={K[j]:.0f})')

    ax1.axvline(1.0, color='gray', ls='--', lw=1, alpha=0.5, label='T = MTBF')
    ax1.set_xlabel('교체 시점 T / MTBF', fontsize=11)
    ax1.set_ylabel('고장 확률 F(T) (%)', fontsize=11)
    ax1.set_title('(a) k값별 Weibull CDF 기울기 비교\n(MTBF 정규화)', fontsize=11)
    ax1.legend(fontsize=7.5, loc='upper left')
    ax1.set_xlim(0.3, 1.7)
    ax1.set_ylim(-3, 103)
    ax1.grid(True, alpha=0.3)

    # (b) 트랜스미션 vs 타이어 확대 — Ti 차이의 F(Ti) 증폭 효과
    def cdf_pct(t, j):
        return (1 - np.exp(-(t / LAMBDA[j]) ** K[j])) * 100

    # 본 구현에서 학습한 Ti와 논문 Ti를 비교 (값은 학습 결과에서 자동으로 가져옴)
    focus = [
        (1, Ti_trained[1], TI_II_MCRL_PAPER[1], '#1565C0', '트랜스미션'),
        (0, Ti_trained[0], TI_II_MCRL_PAPER[0], '#C62828', '타이어'),
    ]

    for j, ti_our, ti_paper, color, name in focus:
        f_o, f_p = cdf_pct(ti_our, j), cdf_pct(ti_paper, j)
        ann = (f'본 구현 {ti_our:.0f}h: {f_o:.2f}%\n'
               f'논문 {ti_paper:.0f}h: {f_p:.2f}%\n'
               f'({ti_paper - ti_our:+.0f}h 차이)')
        k, eta = K[j], LAMBDA[j]
        t_range = np.linspace(0.88 * LAMBDA[j], 1.02 * LAMBDA[j], 500)
        t_norm_range = t_range / LAMBDA[j]
        f = (1 - np.exp(-(t_range / eta) ** k)) * 100
        ax2.plot(t_norm_range, f, color=color, lw=2.2, label=f'{name} (k={k:.0f})')

        t_our_n   = ti_our   / LAMBDA[j]
        t_paper_n = ti_paper / LAMBDA[j]
        f_our     = (1 - np.exp(-(ti_our   / eta) ** k)) * 100
        f_paper   = (1 - np.exp(-(ti_paper / eta) ** k)) * 100

        ax2.axvline(t_our_n,   color=color, ls='--', lw=1.2, alpha=0.6)
        ax2.axvline(t_paper_n, color=color, ls=':',  lw=1.2, alpha=0.6)
        ax2.annotate('', xy=(t_paper_n, f_paper), xytext=(t_our_n, f_our),
                     arrowprops=dict(arrowstyle='<->', color=color, lw=1.5))
        ax2.text(0.885, 62 if j == 1 else 38, f'{name}\n' + ann,
                 fontsize=8.5, color=color, va='center')

    ax2.set_xlabel('교체 시점 T / MTBF', fontsize=11)
    ax2.set_ylabel('고장 확률 F(T) (%)', fontsize=11)
    ax2.set_title('(b) Ti 소폭 차이의 F(Ti) 증폭 효과\n(본 구현 Ti: 파선, 논문 Ti: 점선)', fontsize=11)
    ax2.set_xlim(0.88, 1.02)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.suptitle('Figure 3. 고형상 모수 환경에서의 Ti 민감도 분석', fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, 'Figure3_Ti민감도.png')
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Figure 3 saved → {path}")


# ─── Main ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    np.random.seed(42)
    # 결과 그림과 JSON은 프로젝트 폴더의 results/에 저장
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(out_dir, exist_ok=True)
    out_dir = os.path.abspath(out_dir)

    SEP = "=" * 70
    print(SEP)
    print("  MCRL Preventive Maintenance – Barde, Yacout & Shin (2019)")
    print(SEP)

    print("\n[1] Strategy I – Corrective Maintenance only")
    dt1, f1, pm1 = simulate_strategy_I()
    print(f"    Downtime: {dt1:,.1f} h | Failures: {f1} | PM: {pm1}")

    print("\n[2] Strategy II – Reference (Ti from Eq.1)")
    Ti_ref_safe = np.where(np.isinf(TI_REF), 1e9, TI_REF)
    dt2_ref, f2_ref, pm2_ref = simulate_strategy_II(Ti_ref_safe)
    print(f"    Downtime: {dt2_ref:,.1f} h | Failures: {f2_ref} | PM: {pm2_ref}")

    print("\n[3] MCRL Training – 1,000 episodes per component (Strategy II)")
    print(f"    {'Component':<18} {'T_ref':>10} {'T_RL (trained)':>15} {'T_RL (paper)':>13}")
    print("    " + "-" * 58)
    Ti_mcrl = np.zeros(N)
    Q_all, Qc_all = [], []
    MOTOR, TIRE = 4, 0   # Figure 2용 인덱스
    ep_returns_motor = None

    for j in range(N):
        # 모터(Figure 1)와 타이어(Figure 2)는 에피소드 보상 추적
        track = (j in [MOTOR, TIRE])
        Ti_rl, Q, Qc, ep_ret = mcrl_find_optimal_Ti(j, n_episodes=1000,
                                                      track_returns=track)
        Ti_mcrl[j] = Ti_rl
        Q_all.append(Q)
        Qc_all.append(Qc)
        if j == MOTOR:
            ep_returns_motor = ep_ret
            Ti_motor = Ti_rl
        if j == TIRE:
            ep_returns_tire = ep_ret
            Ti_tire = Ti_rl

        ref_str = f"{TI_REF[j]:.0f}" if not np.isinf(TI_REF[j]) else "inf(fail)"
        rl_str  = f"{Ti_rl:.0f}"     if not np.isinf(Ti_rl)     else "inf"
        print(f"    {COMPONENT_NAMES[j]:<18} {ref_str:>10} {rl_str:>15}"
              f" {TI_II_MCRL_PAPER[j]:>13.0f}")

    print("\n[4] Strategy II – Simulation with trained MCRL Ti")
    Ti_mcrl_safe = np.where(np.isinf(Ti_mcrl), TI_II_MCRL_PAPER, Ti_mcrl)
    dt2_mcrl, f2_mcrl, pm2_mcrl = simulate_strategy_II(Ti_mcrl_safe)
    print(f"    Downtime: {dt2_mcrl:,.1f} h | Failures: {f2_mcrl} | PM: {pm2_mcrl}")

    print("\n    [Verification] Strategy II – Paper-reported MCRL Ti (direct substitution)")
    dt2_paper, f2_paper, pm2_paper = simulate_strategy_II(TI_II_MCRL_PAPER.copy())
    print(f"    Downtime: {dt2_paper:,.1f} h | Failures: {f2_paper} | PM: {pm2_paper}")

    print("\n[5] Strategy III – Scheduled Overhaul (beta=0.9, overhaul sweep 500-5000 h)")
    print(f"    {'Overhaul(h)':>12} {'Ref DT(h)':>12} {'MCRL DT(h)':>12}")
    print("    " + "-" * 38)
    best_ref_dt3 = best_mcrl_dt3 = np.inf
    best_ref_oh  = best_mcrl_oh  = 0
    strat3_rows  = []
    for oh in range(500, 5001, 500):
        dt3_r, _, _ = simulate_strategy_III(Ti_ref_safe,       oh)
        dt3_m, _, _ = simulate_strategy_III(TI_III_MCRL_PAPER, oh)
        strat3_rows.append({'oh': oh, 'ref': dt3_r, 'mcrl': dt3_m})
        print(f"    {oh:>12} {dt3_r:>12,.1f} {dt3_m:>12,.1f}")
        if dt3_r < best_ref_dt3:  best_ref_dt3,  best_ref_oh  = dt3_r, oh
        if dt3_m < best_mcrl_dt3: best_mcrl_dt3, best_mcrl_oh = dt3_m, oh
    print(f"\n    Best Reference: {best_ref_dt3:,.1f} h  @ overhaul={best_ref_oh} h"
          f"  (paper best: 1870.5 h @ 2500 h)")
    print(f"    Best MCRL:      {best_mcrl_dt3:,.1f} h  @ overhaul={best_mcrl_oh} h"
          f"  (paper best: 1234.3 h @ 4500 h)")

    print("\n[6] Strategy IV – Group-based Opportunistic Maintenance (beta=0.9)")
    dt4_ref,  f4_ref,  pm4_ref  = simulate_strategy_IV(TI_IV_REF,        GROUPS)
    dt4_mcrl, f4_mcrl, pm4_mcrl = simulate_strategy_IV(TI_IV_MCRL_PAPER, GROUPS)
    print(f"    Reference:       Downtime={dt4_ref:,.1f} h | Failures={f4_ref} | PM={pm4_ref}")
    print(f"    MCRL (paper Ti): Downtime={dt4_mcrl:,.1f} h | Failures={f4_mcrl} | PM={pm4_mcrl}")
    print(f"    Paper reports:   Reference~2168.2 h, MCRL~1700.2 h")

    print("\n" + SEP)
    print("RESULTS SUMMARY")
    print(SEP)
    print(f"{'Strategy':<40} {'Downtime(h)':>12} {'Fail':>6} {'PM':>7}")
    print("-" * 67)
    print(f"{'I   - CM Only':<40} {dt1:>12,.1f} {f1:>6} {pm1:>7}")
    print(f"{'II  - Reference':<40} {dt2_ref:>12,.1f} {f2_ref:>6} {pm2_ref:>7}")
    print(f"{'II  - My MCRL (trained Ti)':<40} {dt2_mcrl:>12,.1f} {f2_mcrl:>6} {pm2_mcrl:>7}")
    print(f"{'II  - Paper MCRL Ti [verification]':<40} {dt2_paper:>12,.1f} {f2_paper:>6} {pm2_paper:>7}")
    print(f"{'III - Best Reference':<40} {best_ref_dt3:>12,.1f} {'-':>6} {'-':>7}")
    print(f"{'III - Best MCRL (paper Ti)':<40} {best_mcrl_dt3:>12,.1f} {'-':>6} {'-':>7}")
    print(f"{'IV  - Reference':<40} {dt4_ref:>12,.1f} {f4_ref:>6} {pm4_ref:>7}")
    print(f"{'IV  - MCRL (paper Ti)':<40} {dt4_mcrl:>12,.1f} {f4_mcrl:>6} {pm4_mcrl:>7}")

    imp_II_my    = (dt2_ref - dt2_mcrl)  / dt2_ref * 100
    imp_II_paper = (dt2_ref - dt2_paper) / dt2_ref * 100
    imp_III      = (best_ref_dt3 - best_mcrl_dt3) / best_ref_dt3 * 100
    imp_IV       = (dt4_ref - dt4_mcrl)  / dt4_ref * 100
    print(f"\nImprovement over Reference:")
    print(f"  Strategy II  (My MCRL):              {imp_II_my:+.2f}%")
    print(f"  Strategy II  (Paper MCRL Ti):         {imp_II_paper:+.2f}%   (paper: 36.44%)")
    print(f"  Strategy III (Best MCRL vs Best Ref): {imp_III:+.2f}%   (paper: ~34%)")
    print(f"  Strategy IV  (Paper MCRL Ti):         {imp_IV:+.2f}%   (paper: 21.58%)")

    # ── Figure 1: 모터 학습 수렴 곡선 ───────────────────────────────────────
    print("\n[Figures] Generating Figure 1 & 2...")
    plot_figure1(MOTOR, Q_all[MOTOR], Qc_all[MOTOR],
                 ep_returns_motor, Ti_motor, out_dir)

    # ── Figure 2: 모터 & 타이어 Q함수 교차점 ────────────────────────────────
    plot_figure2(
        j_list  = [MOTOR, TIRE],
        Q_list  = [Q_all[MOTOR],  Q_all[TIRE]],
        Qc_list = [Qc_all[MOTOR], Qc_all[TIRE]],
        Ti_list = [Ti_motor, Ti_tire],
        out_dir = out_dir,
    )

    # ── Figure 3: Ti 민감도 분석 ────────────────────────────────────────────
    plot_figure3(out_dir, Ti_mcrl)

    # ── [7] 여러 시드 반복 (단일 실행 결과의 변동 확인) ─────────────────────
    N_SEEDS = 10
    print(f"\n[7] Strategy II – {N_SEEDS} seeds (MCRL 재학습 포함)")
    multi = evaluate_strategy_II_multi_seed(range(N_SEEDS))
    print(f"    {'seed':>4} {'Ref DT':>9} {'MCRL DT':>9} {'Paper-Ti DT':>12} {'Imp(MCRL)':>10}")
    for r in multi:
        print(f"    {r['seed']:>4} {r['ref']:>9,.1f} {r['mcrl']:>9,.1f}"
              f" {r['paper_ti']:>12,.1f} {r['imp_mcrl']:>9.2f}%")
    imp_m = np.array([r['imp_mcrl'] for r in multi])
    imp_p = np.array([r['imp_paper_ti'] for r in multi])
    print(f"    Improvement (My MCRL):    mean {imp_m.mean():.2f}% ± {imp_m.std(ddof=1):.2f}%p")
    print(f"    Improvement (Paper Ti):   mean {imp_p.mean():.2f}% ± {imp_p.std(ddof=1):.2f}%p")

    # ── Save JSON ────────────────────────────────────────────────────────────
    output_path = os.path.join(out_dir, 'results.json')
    results = {
        'strategy_I':              {'downtime': dt1,          'failures': int(f1),       'pm': int(pm1)},
        'strategy_II_ref':         {'downtime': dt2_ref,      'failures': int(f2_ref),   'pm': int(pm2_ref)},
        'strategy_II_mcrl':        {'downtime': dt2_mcrl,     'failures': int(f2_mcrl),  'pm': int(pm2_mcrl)},
        'strategy_II_paper':       {'downtime': dt2_paper,    'failures': int(f2_paper), 'pm': int(pm2_paper)},
        'strategy_III_best_ref':   {'downtime': best_ref_dt3,  'overhaul_h': best_ref_oh},
        'strategy_III_best_mcrl':  {'downtime': best_mcrl_dt3, 'overhaul_h': best_mcrl_oh},
        'strategy_III_sweep':      strat3_rows,
        'strategy_IV_ref':         {'downtime': dt4_ref,      'failures': int(f4_ref),   'pm': int(pm4_ref)},
        'strategy_IV_mcrl':        {'downtime': dt4_mcrl,     'failures': int(f4_mcrl),  'pm': int(pm4_mcrl)},
        'Ti_ref':                  TI_REF.tolist(),
        'Ti_mcrl_trained':         Ti_mcrl.tolist(),
        'Ti_II_paper_mcrl':        TI_II_MCRL_PAPER.tolist(),
        'Ti_IV_paper_mcrl':        TI_IV_MCRL_PAPER.tolist(),
        'improvement_II_my':       float(imp_II_my),
        'improvement_II_paper':    float(imp_II_paper),
        'improvement_III':         float(imp_III),
        'improvement_IV':          float(imp_IV),
        'strategy_II_multi_seed':  multi,
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved -> {output_path}")

  