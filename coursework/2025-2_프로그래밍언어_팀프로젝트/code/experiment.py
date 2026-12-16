# 목적:
#   - B=8대를 고정한 상태에서
#   - 29대 근처(총 설비 29~30대)에서 여러 조합으로 바꿔 보며
#   - 각 조합의 Output / Input / Profit 을 비교하고,
#   - 설비 수별(29/30)로 Profit 상위 몇 개를 보여준다. (발표자료 25p)
#
# 주의:
#   - WIP_LIMIT = 2 * (총 설비 수)
#   - B_WIP_LIMIT = 2 * (B 설비 수)
#   - AMR = 3대, AVG_SYS_LT = 0 (리드타임 기반 투입 제한 끔) 으로 파라미터 고정
#   - 나머지 시뮬 로직은 전부 기존 sim_core / kpi 그대로 사용.

import sim_core
from sim_core import FactoryConfig
from kpi import profit
from config import global_variable

# ------------------------------------------------------------
# 1. 전체 좌표 30개
# ------------------------------------------------------------
ALL_COORDS = [
    (14,3), (14,5), (14,7), (14,13), (14,15), (14,17),
    (22,3), (22,5), (22,7), (22,13), (22,15), (22,17),
    (30,3), (30,5), (30,7), (30,13), (30,15), (30,17),
    (38,3), (38,5), (38,7), (38,13), (38,15), (38,17),
    (46,3), (46,5), (46,7), (46,13), (46,15), (46,17),
]


def build_machine_positions_from_flat(machine_counts):
    """
    A→B→C→D→E 순서로 ALL_COORDS를 앞에서부터 잘라서 설비 위치를 만든다.
    """
    total_needed = sum(machine_counts.values())
    if total_needed > len(ALL_COORDS):
        raise ValueError(
            f"Total machines {total_needed} > available coords {len(ALL_COORDS)}"
        )

    machine_positions = {}
    idx = 0
    for stage in ["A", "B", "C", "D", "E"]:
        cnt = machine_counts.get(stage, 0)
        machine_positions[stage] = ALL_COORDS[idx:idx+cnt]
        idx += cnt

    return machine_positions


def set_wip_limits_by_machines(machine_counts):
    """
    WIP_LIMIT / B_WIP_LIMIT을 설비 수 기준으로 자동 설정.
    - 전체 WIP 상한 = n * 총 설비 수
    - B공정 WIP 상한 = n * B 설비 수
    """
    total_machines = sum(machine_counts.values())
    b_machines = machine_counts.get("B", 0)

    sim_core.WIP_LIMIT = 2 * total_machines
    sim_core.B_WIP_LIMIT = 2 * b_machines
    sim_core.AVG_SYS_LT = 0   # 투자안 비교 단계에서는 시간 기반 투입 제한을 쓰지 않음

    print(f"  -> WIP_LIMIT = {sim_core.WIP_LIMIT}, B_WIP_LIMIT = {sim_core.B_WIP_LIMIT}")


def run_one_scenario(machine_counts,
                     sim_time: float = 1296000.0,
                     seed: int = 0,
                     amr_count: int = 3):
    """
    주어진 machine_counts(A,B,C,D,E) 한 조합에 대해 시뮬레이션 실행 후,
    Output / Input / Profit 을 요약해서 반환.
    """
    total_m = sum(machine_counts.values())
    print("\n" + "="*70)
    print(f"Scenario (total={total_m}): {machine_counts}")

    # 1) WIP 제한 설정
    set_wip_limits_by_machines(machine_counts)

    # 2) 설비 좌표 매핑
    machine_positions = build_machine_positions_from_flat(machine_counts)

    # 3) FactoryConfig 설정
    cfg = FactoryConfig(
        sim_time=sim_time,
        seed=seed,
        feed_sequence=("ProdA", "ProdB"),  # 기본 패턴 (실제로는 select_product_by_line_state에서 교정)
        amr_count=amr_count,
        machine_counts=machine_counts,
        machine_positions=machine_positions,
    )

    # 4) 시뮬레이션 실행
    sim_core.simulate(cfg)

    # 5) 결과 수집
    out_A = len(global_variable.STOCKERS["STK-01"].list_jobs_A())
    out_B = len(global_variable.STOCKERS["STK-01"].list_jobs_B())
    input_A = global_variable.FEED_COUNT_A
    input_B = global_variable.FEED_COUNT_B
    output_pairs = min(out_A, out_B)

    # Profit 계산 (kpi.py)
    profit_value = profit(amr_count=amr_count, machine_counts=machine_counts)

    summary = {
        "total_m": total_m,
        "A": machine_counts.get("A", 0),
        "B": machine_counts.get("B", 0),
        "C": machine_counts.get("C", 0),
        "D": machine_counts.get("D", 0),
        "E": machine_counts.get("E", 0),
        "out_A": out_A,
        "out_B": out_B,
        "pairs": output_pairs,
        "in_A": input_A,
        "in_B": input_B,
        "tot_in": input_A + input_B,
        "profit": profit_value,
    }

    print(
        f"Result: Pairs={output_pairs}, "
        f"OutA={out_A}, OutB={out_B}, "
        f"InA={input_A}, InB={input_B}, "
        f"Profit={profit_value:.4f}"
    )

    return summary


if __name__ == "__main__":
    SIM_TIME = 1296000.0  # 15일
    SEED = 0
    AMR_COUNT = 3

    all_results = []

    # --------------------------------------------------------
    # 29대 근처 탐색:
    #   - A: 5~6, C: 5~6, B: 8~9 D: 4~6, E: 4~6
    #   - 총 설비 수가 29, 30인 조합만 시뮬
    # --------------------------------------------------------
    for A in range(5, 7):  # 5,6
        for B in range(8,10): # 8,9
            for C in range(5, 7):  # 5,6
                for D in range(4, 7):  # 4,5,6
                    for E in range(4, 7):  # 4,5,6
                    
                        machine_counts = {"A": A, "B": B, "C": C, "D": D, "E": E}
                        total_m = sum(machine_counts.values())
                        if total_m not in (29, 30):
                            continue

                        summary = run_one_scenario(
                            machine_counts=machine_counts,
                            sim_time=SIM_TIME,
                            seed=SEED,
                            amr_count=AMR_COUNT,
                        )
                        all_results.append(summary)

    # --------------------------------------------------------
    # 결과 정리: 설비 수(28/29/30)별로 Profit TOP 5 출력
    # --------------------------------------------------------
    print("\n" + "#" * 90)
    print("=== 29 / 30대 조합별 Profit 상위 결과 정리 ===")
    print("#" * 90)

    for total_m in (29, 30):
        group = [r for r in all_results if r["total_m"] == total_m]
        if not group:
            continue

        group.sort(key=lambda x: x["profit"], reverse=True)

        print(f"\n--- total_m = {total_m} (상위 {min(5, len(group))}개) ---")
        header = (
            "A B C D E  "
            "OutA  OutB  Pairs  "
            "InA   InB   TotIn  "
            "Profit"
        )
        print(header)
        print("-" * len(header))

        for r in group[:5]:
            line = (
                f"{r['A']:>1} {r['B']:>1} {r['C']:>1} {r['D']:>1} {r['E']:>1}  "
                f"{r['out_A']:>5} {r['out_B']:>5} {r['pairs']:>6}  "
                f"{r['in_A']:>5} {r['in_B']:>5} {r['tot_in']:>7}  "
                f"{r['profit']:.4f}"
            )
            print(line)
