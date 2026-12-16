import sim_core
from sim_core import *
from kpi import information, profit, system_lead_time
from config import global_variable
from visualization import animate_from_amr_runs

# A(산화),B(노광),C(식각),D(증착),E(계측)
# 제품 A : ProdA / 제품 B : ProdB
# Stocker : STK-01
# warehouse : WH-01
#
# 최종안 (발표자료 27p): 최적 운영 전략 + 최적 설비 투자
#   설비 29대 (A5 / B8 / C6 / D5 / E5), AMR 4대
#   WIP = 53, B_WIP = 21, AVG_SYS_LT = 16200
if __name__ == "__main__":
    # 설비 위치 좌표 (A→B→C→D→E 순서로 배치)
    machine_positions = {
        "A": [(14,3), (14,5), (14,7), (14,13), (14,15)],
        "B": [(14,17), (22,3), (22,5), (22,7), (22,13), (22,15), (22,17), (30,3)],
        "C": [(30,5), (30,7), (30,13), (30,15), (30,17), (38,3)],
        "D": [(38,5), (38,7), (38,13), (38,15), (38,17)],
        "E": [(46,3), (46,5), (46,7), (46,13), (46,15)],
    }
    # 설비 개수 (총 29대)
    machine_counts = {"A": 5, "B": 8, "C": 6, "D": 5, "E": 5}

    # AMR 대수
    amr_count = 4

    # 운영 파라미터 (튜닝 결과)
    sim_core.WIP_LIMIT = 53       # 전체 WIP 상한
    sim_core.B_WIP_LIMIT = 21     # 병목(B 공정) WIP 상한
    sim_core.AVG_SYS_LT = 16200   # 평균 리드타임(s) 기반 종료 직전 투입 제한

    cfg = sim_core.FactoryConfig(
        sim_time=1296000,          # 15일 = 1,296,000초
        seed=20,
        feed_sequence=("ProdA", "ProdB"),
        amr_count=amr_count,
        machine_counts=machine_counts,
        machine_positions=machine_positions,
    )
    sim_core.simulate(cfg)

    # 결과
    information()
    profit(amr_count=amr_count, machine_counts=machine_counts)
    system_lead_time()

    # AMR 이동 애니메이션 (필요할 때 주석 해제)
    '''animate_from_amr_runs(global_variable.amr_runs, interval_ms=10,
                        frames=1000,
                        trail=True,
                        machine_positions=machine_positions)'''
