"""물류혼잡지수(LCI) 산출: 트램 공사 차선 통제(S) x 신규 입주 택배 물량(D).

입력 (data/)
  tram_lane_control.csv        공구별 통제 기간, S, 속도, 완화플래그
  daejeon_move_in_2026_2027.csv 입주 예정 30개 단지와 공구 귀속(section)
  lag_by_gu.csv                구별 수요 집중 시차(개월)

출력 (results/)
  tables/lci_matrix.csv        공구 x 분기 S, D, LCI, 등급
  tables/lci_max_by_section.csv 공구별 최대 LCI와 최종 판정
  tables/action_calendar.csv   실행 캘린더(트리거·처방 단계)
  figures/lci_heatmap.png      공구 x 분기 LCI 히트맵
  figures/lci_timeline.png     공구별 분기 LCI 추이

실행: python code/lci_analysis.py  (폴더 루트에서)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, TAB, FIG = ROOT / "data", ROOT / "results" / "tables", ROOT / "results" / "figures"

PARCELS_PER_PERSON = 9.3      # 1인당 월평균 택배 이용 횟수 (2024 생활물류서비스 보고서)
PERSONS_PER_HH = 2.1          # 대전 세대당 평균 인구수 (행정안전부)
PARCELS_PER_HH = PARCELS_PER_PERSON * PERSONS_PER_HH  # 19.53건/월

SCENARIOS = {"A": (0.4, 0.4, 0.2), "B": (0.5, 0.3, 0.2)}   # 균등, 공급 중심
GRADES = ["안전", "관심", "주의", "위험"]
QUARTERS = pd.period_range("2026Q1", "2027Q4", freq="Q")


def grade(lci: float) -> int:
    """0.2 / 0.4 / 0.6 경계로 0(안전)~3(위험)."""
    return sum(lci >= t for t in (0.2, 0.4, 0.6))


def supply_shock(ctrl: pd.DataFrame) -> pd.DataFrame:
    """통제 기간과 겹치는 분기는 분기 전체에 S를 부여, 나머지는 0."""
    rows = []
    for _, c in ctrl.iterrows():
        start = pd.Period(c.control_start, "Q")
        end = pd.Period(c.control_end, "Q")
        for q in QUARTERS:
            rows.append((c.section, q, c.S if start <= q <= end else 0.0))
    return pd.DataFrame(rows, columns=["section", "quarter", "S"])


def demand_shock(move_in: pd.DataFrame, lag: pd.DataFrame) -> pd.DataFrame:
    """공구에 귀속된 단지만, 구별 시차를 더한 월의 분기에 D를 집계."""
    m = move_in.dropna(subset=["section"]).merge(lag[["gu", "lag_months"]], on="gu")
    month = pd.PeriodIndex(m.move_in, freq="M") + m.lag_months.to_numpy()
    m["quarter"] = month.asfreq("Q")
    m["D"] = m.households * PARCELS_PER_HH
    return (m.groupby(["section", "quarter"])
             .agg(households=("households", "sum"), D=("D", "sum"),
                  complexes=("complex", lambda s: ", ".join(s)))
             .reset_index())


def main() -> None:
    ctrl = pd.read_csv(DATA / "tram_lane_control.csv")
    move_in = pd.read_csv(DATA / "daejeon_move_in_2026_2027.csv")
    lag = pd.read_csv(DATA / "lag_by_gu.csv")

    df = supply_shock(ctrl).merge(demand_shock(move_in, lag), on=["section", "quarter"], how="left")
    df[["households", "D"]] = df[["households", "D"]].fillna(0)
    df["complexes"] = df.complexes.fillna("")
    df["D_norm"] = df.D / df.D.max()

    for name, (w1, w2, w3) in SCENARIOS.items():
        df[f"LCI_{name}"] = w1 * df.S + w2 * df.D_norm + w3 * df.S * df.D_norm
        df[f"grade_{name}"] = df[f"LCI_{name}"].map(grade)

    # 두 시나리오 판정이 다르면 낮은 등급을 채택하고 경계 구간으로 표시
    df["grade_lci"] = df[["grade_A", "grade_B"]].min(axis=1)
    df["boundary"] = df.grade_A != df.grade_B
    # 완화플래그 공구는 최종 판정을 한 단계 낮춤
    flag = df.section.map(ctrl.set_index("section").mitigation_flag).astype(bool)
    df["grade_final"] = (df.grade_lci - flag.astype(int)).clip(lower=0)
    for col in ["grade_A", "grade_B", "grade_lci", "grade_final"]:
        df[col + "_label"] = df[col].map(GRADES.__getitem__)

    order = ctrl.section.tolist()
    df["section"] = pd.Categorical(df.section, order, ordered=True)
    df = df.sort_values(["section", "quarter"]).reset_index(drop=True)
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["quarter"] = out.quarter.astype(str)
    out.round(4).to_csv(TAB / "lci_matrix.csv", index=False, encoding="utf-8-sig")

    # 공구별 최대 LCI (시나리오 A 기준)
    idx = df.groupby("section", observed=True).LCI_A.idxmax()
    best = df.loc[idx, ["section", "quarter", "S", "households", "LCI_A", "LCI_B",
                        "grade_lci_label", "grade_final_label"]].copy()
    best["quarter"] = best.quarter.astype(str)
    best.round(3).to_csv(TAB / "lci_max_by_section.csv", index=False, encoding="utf-8-sig")
    print("D_max =", round(df.D.max(), 1), "건/월  (", int(df.households.max()), "세대 )")
    print(best.round(3).to_string(index=False))

    # 실행 캘린더: 관심 이상 분기의 직전 분기에 트리거
    action = {1: "1차: 시간대·물량 재편", 2: "1차: 시간대·물량 재편", 3: "2차: 임시 아웃소싱"}
    cal = []
    for sec, g in df.groupby("section", observed=True):
        g = g.set_index("quarter")
        hot = g[g.grade_final >= 1]
        for q, r in hot.iterrows():
            step = action[int(r.grade_final)]
            prev = q - 1
            if prev not in hot.index or hot.loc[prev].grade_final < r.grade_final:
                cal.append((str(prev), sec, "트리거", f"{step} 개시", r.complexes))
            cal.append((str(q), sec, r.grade_final_label, f"{step} 실행", r.complexes))
        # 3차(정규 증원)는 주의 이상이 2개 분기 이상 연속될 때만
        runs = (g.grade_final >= 2).astype(int)
        if (runs.rolling(2).sum() >= 2).any():
            cal.append(("-", sec, "검토", "3차: 정규 인력 증원 검토", ""))
    cal = pd.DataFrame(cal, columns=["quarter", "section", "status", "action", "complexes"])
    cal = cal.drop_duplicates(["quarter", "section", "status"]).sort_values(["quarter", "section"])
    cal.to_csv(TAB / "action_calendar.csv", index=False, encoding="utf-8-sig")
    print(cal.to_string(index=False))

    plot(df, order)


def plot(df: pd.DataFrame, order: list) -> None:
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    labels = [str(q) for q in QUARTERS]

    mat = df.pivot(index="section", columns="quarter", values="LCI_A").loc[order]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(mat.to_numpy(), cmap="OrRd", vmin=0, vmax=0.7, aspect="auto")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(order)), order)
    for i, sec in enumerate(order):
        for j, q in enumerate(QUARTERS):
            v = mat.loc[sec, q]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v >= 0.45 else "black")
    fig.colorbar(im, ax=ax, label="LCI (균등 시나리오)")
    ax.set_title("공구 × 분기 물류혼잡지수(LCI)")
    fig.tight_layout()
    fig.savefig(FIG / "lci_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for sec in order:
        s = mat.loc[sec]
        ax.plot(labels, s.to_numpy(), marker="o", label=sec)
    for t, name in [(0.2, "관심"), (0.4, "주의"), (0.6, "위험")]:
        ax.axhline(t, color="gray", lw=0.8, ls="--")
        ax.text(len(labels) - 0.6, t + 0.008, name, color="gray", fontsize=9)
    ax.set_ylabel("LCI (균등 시나리오)")
    ax.set_ylim(0, 0.72)
    ax.set_title("공구별 분기 LCI 추이")
    ax.legend(ncol=5, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "lci_timeline.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
