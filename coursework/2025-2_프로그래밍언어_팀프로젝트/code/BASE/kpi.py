from config import global_variable
from typing import Dict

def information():
    print("=== 생산 요약 ===")
    print(f"Stocker K | Out제품 수: {global_variable.FEED_COUNT}")
    print(f"  - ProdA: {global_variable.FEED_COUNT_A}")
    print(f"  - ProdB: {global_variable.FEED_COUNT_B}")
    print("A 총 보관 수:", len(global_variable.STOCKERS["STK-01"].list_jobs_A()))
    print("B 총 보관 수:", len(global_variable.STOCKERS["STK-01"].list_jobs_B()))

def profit(amr_count, machine_counts: Dict): 
    # --- Output / Input 계산 ---
    parameter = {"A": 4, "B": 9, "C": 8, "D": 8, "E": 5.5}
    t = 0
    out_A = len(global_variable.STOCKERS["STK-01"].list_jobs_A())
    out_B = len(global_variable.STOCKERS["STK-01"].list_jobs_B())
    input_A = global_variable.FEED_COUNT_A
    input_B = global_variable.FEED_COUNT_B
    for machine_type, count in machine_counts.items():
        t += count * parameter[machine_type]
    p = (100*min(out_A,out_B)
        - 5*(input_A+input_B))
    profit = p / (t + 0.011*amr_count)

    print("=== Profit 계산 디버그 ===")
    print(f"OutputA: {out_A},OutputB: {out_B}, OutputPairs(min): {min(out_A,out_B)}")
    print(f"InputA: {input_A}, InputB: {input_B}, TotalInput: {input_A+input_B}")
    print("profit: ", round(profit, 2)*100000, "원")

def system_lead_time():
    stocker = global_variable.STOCKERS.get("STK-01")
    #if stocker is None:
    #    print("[SysLT] Stocker STK-01이 없어 리드타임 계산 불가")
    #    return

    finished_A = stocker.list_jobs_A()
    finished_B = stocker.list_jobs_B()
    finished_ids = finished_A + finished_B

    #if not finished_ids:
    #    print("[SysLT] 완제품이 없어 리드타임 계산 불가")
    #    return

    sum_lt_A = 0.0
    sum_lt_B = 0.0
    n_A = 0
    n_B = 0

    for job_id in finished_ids:
        job = global_variable.JOBS.get(job_id)
        if job is None:
            continue
        if job.finished_at is None:
            # 아직 완전히 끝나지 않은 Job이면 스킵
            continue

        lt = job.finished_at - job.created_at
        if lt < 0:
            continue

        prod = job.product  # "ProdA" / "ProdB"
        if prod == "ProdA":
            sum_lt_A += lt
            n_A += 1
        elif prod == "ProdB":
            sum_lt_B += lt
            n_B += 1

    if n_A > 0:
        avg_A = sum_lt_A / n_A
    else:
        avg_A = 0.0

    if n_B > 0:
        avg_B = sum_lt_B / n_B
    else:
        avg_B = 0.0

    total_sum = sum_lt_A + sum_lt_B
    total_n = n_A + n_B
    if total_n > 0:
        avg_all = total_sum / total_n
    else:
        avg_all = 0.0

    print("=== System Lead Time ===")
    print(f"ProdA: avg={avg_A:.2f}s")
    print(f"ProdB: avg={avg_B:.2f}s")
    print(f"전체 : avg={avg_all:.2f}s")
