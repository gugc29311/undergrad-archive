
import math, random, heapq
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from data_structures import *
from config import *
from config import global_variable
from logger import _amr_push_task,_amr_pop_task

# === WIP 최대값 기록용 전역 변수 === 과업 3 디버그
MAX_SYS_WIP = 0   # 시뮬 동안 전체 WIP의 최대값
MAX_B_WIP   = 0   # 시뮬 동안 B 공정 WIP의 최대값
_PATH_CACHE = {}

# === 최종 운영 파라미터 (발표자료 27p 최적안) ===
WIP_LIMIT: int = 53         # 전체 WIP 상한 (과투입 억제)
B_WIP_LIMIT: int = 21       # 병목 B 공정 WIP 상한 (병목 완화)
AVG_SYS_LT: float = 16200   # Lot 평균 리드타임(s): 남은 시간이 이보다 짧으면 투입 제한
############################################################### 과업 3 추가

def simulate(cfg: FactoryConfig):
    '''시나리오별 설정으로 실행'''
    reset_sim() # 전역 상태 초기화 config에 있음
    global _OBSTACLES_CACHE, MAX_SYS_WIP, MAX_B_WIP, _PATH_CACHE # 과업 1,3
    _OBSTACLES_CACHE = None      # 새 시뮬레이션마다 장애물 캐시 초기화 과업 1
    _PATH_CACHE = {}
    MAX_SYS_WIP = 0
    MAX_B_WIP = 0
    global_variable.CURRENT_CFG = cfg
    global_variable.SIM_END = float(cfg.sim_time) if cfg.sim_time and cfg.sim_time > 0 else float("inf")
    build_factory(cfg)  # 공장/설비/창고/AMR 생성 config에 있음
    random.seed(cfg.seed)
    global_variable.FEED_SEQ = list(cfg.feed_sequence) if cfg.feed_sequence else ["ProdA","ProdB"]
    global_variable.FEED_IDX = 0
    schedule(0.0, bootstrap_start) # t=0에 시작 이벤트 등록 config에 있음
    run()                           # 이벤트 루프 시작


def enqueue_to_machine(m: Machine, job: Job):
    '''설비 input_buf에 제품'''
    was_idle = (m.processing_job is None) and (m.waiting_done is None)
    m.input_buf.append(job)
    job.pending_stage = None
    release_input(m)
    if was_idle:
        log(f"{job.job_id}: {m.name} input_buf 적재 → 즉시 가공 시도 (len={len(m.input_buf)})")
    else:
        log(f"{job.job_id}: {m.name} input_buf 대기 (len={len(m.input_buf)})")
    try_start_processing(m)


def on_finish_processing(m: Machine):
    '''Machine 공정 완료'''
    job = m.processing_job
    m.processing_job = None
    log(f"{job.job_id}: {m.stage} 완료 @ {m.name}")

    if m.output_buf is None: 
        m.output_buf = job
        log(f"{m.name} output_buf ← {job.job_id}")
        move_to_next_stage_from_output(m)   
        try_start_processing(m)             
    else:
        m.waiting_done = job 
        log(f"{m.name} output 꽉참 → {job.job_id} waiting_done 대기")

def bootstrap_start():
    """시뮬레이션 시작 시 한 번만 호출: A가 비어있으면 WH→A 바로 투입"""
    while True:
        next_machines = global_variable.MACHINES.get("A", [])
        if not next_machines:
            break
        slot_ok = [m for m in next_machines if has_free_input(m)]
        if not slot_ok:
            break

        if not global_variable.WAREHOUSE or not global_variable.WAREHOUSE.inventory:
            generate_one_job()

        if not global_variable.WAREHOUSE.inventory:
            break
        
        try_dispatch_from_warehouse_to_A()
######################################################## 과업 1
# 시스템 크기 설정
GRID_X_MIN, GRID_X_MAX = 0, 60
GRID_Y_MIN, GRID_Y_MAX = 0, 20
# 장애물(설비 영역) 설정 함수
def _build_obstacles_from_machines():
    """
    네비게이션 그리드
    1) 설비 주변은 전부 obstacle로 막고
    2) Warehouse, Stocker, 각 설비 input/output 포트 위치는 다시 풀어주기
    """
    obstacles = set()
    cfg = global_variable.CURRENT_CFG

    # 1) 설비 중심 좌표를 기준으로 "몸통" 영역 막기
    if cfg and cfg.machine_positions:
        for stage, centers in cfg.machine_positions.items():
            for (x, y) in centers:
                x = int(round(x))
                y = int(round(y))
                # 설비 주변 4x2 영역을 장애물로 설정 설비 중심 기준 좌표 설정
                for xx in range(x - 2, x + 2):      # [x-2, x-1, x, x+1]
                    for yy in range(y - 1, y + 1):  # [y-1, y]
                        obstacles.add((xx, yy))

    # 2) 네비게이션 그리드 방식: "반드시 지나가야 하는 위치"는 다시 풀어주기
    #    (Warehouse / Stocker / 각 설비 포트)

    # 2-1) Warehouse 위치는 통과 가능해야 함
    wh = global_variable.WAREHOUSE
    if wh is not None:
        wx, wy = _to_grid_xy(wh.xy)
        obstacles.discard((wx, wy))   # 있으면 제거, 없으면 무시

    # 2-2) Stocker 위치들도 통로로 열어주기
    for stk in global_variable.STOCKERS.values():
        sx, sy = _to_grid_xy(stk.xy)
        obstacles.discard((sx, sy))

    # 2-3) 각 설비의 input_port / output_port 도 출입구니까 열어주기
    for machines in global_variable.MACHINES.values():
        for m in machines:
            for port_xy in (m.input_port, m.output_port):
                px, py = _to_grid_xy(port_xy)
                obstacles.discard((px, py))
    

    return obstacles

def _get_obstacles():
    """
    캐시된 obstacle set 반환 (맨 처음 호출 시 한 번만 생성)
    """
    global _OBSTACLES_CACHE
    if _OBSTACLES_CACHE is None:
        _OBSTACLES_CACHE = _build_obstacles_from_machines()
    return _OBSTACLES_CACHE

def _to_grid_xy(xy: Tuple[float, float]) -> Tuple[int, int]: 
    """
    실수 좌표를 격자 셀 좌표로 변환 (반올림)
    예: (14.2, 3.7) → (14, 4)
    """
    return int(round(xy[0])), int(round(xy[1]))
def _shortest_steps_dijkstra(start_xy, end_xy, obstacles) -> Optional[int]:
    """
    설비(장애물)를 피해 start_xy -> end_xy 까지 가는 최단 칸 수를 다익스트라로 계산.
    - 격자: GRID_X_MIN ~ GRID_X_MAX, GRID_Y_MIN ~ GRID_Y_MAX
    - 이동: 4방향, 한 칸당 비용 1
    - (start, goal) 결과는 캐시해서 재사용 (레이아웃이 정적이므로)
    - 도달 불가하면 None
    """
    start = _to_grid_xy(start_xy)
    goal = _to_grid_xy(end_xy)
    if start == goal:
        return 0

    def in_grid(c):
        return GRID_X_MIN <= c[0] <= GRID_X_MAX and GRID_Y_MIN <= c[1] <= GRID_Y_MAX

    if not in_grid(start) or not in_grid(goal):
        return None
    if start in obstacles or goal in obstacles:
        return None

    cache_key = (start, goal)
    if cache_key in _PATH_CACHE:
        return _PATH_CACHE[cache_key]

    dist_map = {start: 0}
    pq = [(0, start)]
    visited = set()
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    while pq:
        d, cur = heapq.heappop(pq)
        if cur in visited:
            continue
        if cur == goal:
            _PATH_CACHE[cache_key] = d
            return d
        visited.add(cur)
        cx, cy = cur
        for dx, dy in dirs:
            nb = (cx + dx, cy + dy)
            if not in_grid(nb) or nb in obstacles or nb in visited:
                continue
            nd = d + 1
            if nd < dist_map.get(nb, float("inf")):
                dist_map[nb] = nd
                heapq.heappush(pq, (nd, nb))

    _PATH_CACHE[cache_key] = None
    return None


def _travel_time_with_obstacle(amr, start_xy, end_xy) -> float:
    obstacles = _get_obstacles()
    steps = _shortest_steps_dijkstra(start_xy, end_xy, obstacles)
    if steps is None:
        d = dist(start_xy, end_xy)   # 실패하면 직선거리 fallback
    else:
        d = float(steps)             # 한 칸 = 1m로 가정
    return d / max(amr.speed, 1e-9)

###################################################################################

def reserve_amr(pick_xy: Tuple[float, float],drop_xy: Tuple[float, float],request_time: float,load_sec: float,unload_sec: float,job_id: Optional[str] = None):   #이거 수정해야함
    '''AMR 예약 (ETA 최소) -> 학생들 확장 가능, 입력 변수 (픽업좌표,드롭좌표,요청시간,적재시간,하역시간)
    현재·미래 위치를 모두 고려해 각 AMR의 완료 시각을 예측하고, 가장 빨리 비는 AMR을 뽑아 예약 상태를 즉시 반영'''
    
    if not global_variable.AMRS:
        raise RuntimeError("No AMRs available.")

    cands = []
    
    for a in global_variable.AMRS:
        depart_at = max(request_time, a.free_time) 
        future_start = a.planned_xy if (a.planned_xy is not None and a.free_time > request_time) else a.xy
        t_pick = _travel_time_with_obstacle(a, future_start, pick_xy) # 장애물 기반
        t_drop = _travel_time_with_obstacle(a, pick_xy, drop_xy) # 장애물 기반
        arrive_pick = depart_at + t_pick
        depart_pick = arrive_pick + load_sec         
        arrive_drop = depart_pick + t_drop
        depart_drop = arrive_drop + unload_sec      
        cands.append((depart_drop, arrive_drop, depart_pick, arrive_pick, depart_at, a.name, a, future_start))

    cands.sort()
    depart_drop, arrive_drop, depart_pick, arrive_pick, depart_at, _, amr, future_start = cands[0]

    log(
        f"[Reserve-FINAL] pick={pick_xy} drop={drop_xy} "
        f"chosen={amr.name} | depart@{depart_at:.2f} → arrive_pick@{arrive_pick:.2f} "
        f"(load {depart_pick - arrive_pick:.2f}s) → arrive_drop@{arrive_drop:.2f} "
        f"(unload {depart_drop - arrive_drop:.2f}s) → free@{depart_drop:.2f}"
    )
    
    amr.free_time = depart_drop
    amr.planned_xy = drop_xy

    _amr_push_task(amr,
                job_id=job_id,
                pick_xy=pick_xy, drop_xy=drop_xy,
                depart_at=depart_at,
                arrive_pick=arrive_pick, depart_pick=depart_pick,
                arrive_drop=arrive_drop, depart_drop=depart_drop)


    return {
        "depart_at": depart_at,
        "arrive_pick": arrive_pick,
        "depart_pick": depart_pick,
        "arrive_drop": arrive_drop,
        "depart_drop": depart_drop,
        "amr": amr,
        "future_start": future_start,
        
    }

def try_start_processing(m: Machine):
    '''설비 작업 시작'''
    if (m.processing_job is None) and (not m.input_buf):
        if m.stage == "A":
            pull_from_prev_to(m, policy="cyclemax")
            if not _exists_priority_job_for_A():
                try_dispatch_from_warehouse_to_A()
        else:
            pull_from_prev_to(m, policy="eta")
    if m.waiting_done is not None:
        return
    if m.processing_job is None and m.input_buf:
        max_idx = max(range(len(m.input_buf)), key=lambda i: m.input_buf[i].cycle_idx)
        job = m.input_buf.pop(max_idx)
        s = global_variable.now
        pt = process_time_for(m.stage, job, m); e = s + pt
        m.processing_job = job

        def start():
            log(f"{job.job_id}({job.product}): {m.stage} 시작 @ {m.name} (dur={pt}s, cycle_idx={job.cycle_idx})")
            record_machine_run(m, job, s, e)
            if m.stage == "A":
                kick_dispatch_from_prev_stage("A")
            else:
                kick_dispatch_from_prev_stage(m.stage)
            schedule(e, lambda: on_finish_processing(m))
        schedule(s, start)

def move_to_next_stage_from_output(m: Machine):
    '''다음 설비로 이동'''
    job = m.output_buf
    if job is None or job.reserved or job.in_transit:
        return
    nxt = next_stage_for(job, m.stage)
    if nxt is None: 
        stk = global_variable.STOCKERS.get("STK-01") 
        if not stk:
            m.output_buf = None
            log(f"{job.job_id}: 출하 완료 (Stocker 미구성)")
            if m.waiting_done is not None and m.output_buf is None:
                moved = m.waiting_done; m.waiting_done = None
                m.output_buf = moved
                move_to_next_stage_from_output(m)
            try_start_processing(m)
            return

        drop_xy = stk.xy
        load_sec = load_time_for(m.stage)
        unload_sec = unload_time_for("STK")
        res = reserve_amr(m.output_port, drop_xy, request_time=global_variable.now, load_sec=load_sec, unload_sec=unload_sec,job_id=job.job_id)
        job.reserved = True
        amr = res["amr"]
        depart_at, arrive_pick, depart_pick = res["depart_at"], res["arrive_pick"], res["depart_pick"]
        arrive_drop, depart_drop = res["arrive_drop"], res["depart_drop"]
        future_start = res["future_start"]

        def go_pickup():
            log(f"{amr.name}: 픽업지({m.name}={m.output_port})로 이동 중")
            record_amr_run(amr, job, depart_at, arrive_pick, future_start, m.output_port, loaded=False)
            amr.xy = m.output_port

        def pickup_start():
            log(f"{job.job_id}: {amr.name} 적재 중 ({load_sec:.2f}s) @ {m.name}")

        def pickup_end():
            if m.output_buf is job:
                m.output_buf = None
                job.in_transit = True
                log(f"{job.job_id}: {amr.name} 적재 완료 & 출발 → {drop_xy}")
                record_amr_run(amr, job, depart_pick, arrive_drop, m.output_port, drop_xy, loaded=True)
                
            if m.waiting_done is not None and m.output_buf is None:
                moved = m.waiting_done; m.waiting_done = None
                m.output_buf = moved
                move_to_next_stage_from_output(m)
            try_start_processing(m)

        def drop_arrive():
            amr.xy = drop_xy
            log(f"{job.job_id}: {amr.name} 도착 (하차 대기 시작, {unload_sec:.2f}s) → {drop_xy}")

        def drop_end():
            job.in_transit = False
            job.reserved = False
            # ★ 시스템 리드타임 종료 시각 기록
            job.finished_at = global_variable.now
            log(f"{job.job_id}: {amr.name} 하차 완료 @ Stocker")
            log(f"{job.job_id}: 출하 완료 → Stocker에 보관")
            stk.store(job.job_id)

            if m.waiting_done is not None and m.output_buf is None:
                moved = m.waiting_done; m.waiting_done = None
                m.output_buf = moved
                move_to_next_stage_from_output(m)
            try_start_processing(m)
            _amr_pop_task(amr, job_id=job.job_id, depart_drop=res["depart_drop"])

        schedule(depart_at, go_pickup)
        schedule(arrive_pick, pickup_start)
        schedule(depart_pick, pickup_end)
        schedule(arrive_drop, drop_arrive)
        schedule(depart_drop, drop_end)

        global_variable.amr_waits.setdefault(amr.name, []).append((arrive_pick, depart_pick, job.job_id, "load", m.output_port))
        global_variable.amr_waits.setdefault(amr.name, []).append((arrive_drop, depart_drop, job.job_id, "unload", drop_xy))
        return
    
    next_machines: List[Machine] = global_variable.MACHINES.get(nxt, [])
    if not next_machines:
        log(f"다음 스테이지 '{nxt}' 없음")
        return
    slot_ok = [x for x in next_machines if has_free_input(x)]

    # 입력 슬롯이 하나도 없으면 그대로 대기
    if not slot_ok:
        log(f"{nxt}: 모든 설비 입력 슬롯 꽉참 → {job.job_id} output 대기 유지")
        return

    # ETA(AMR 이동 + 상하차 시간) + 설비 WIP 기반 설비 선택
    load_sec = load_time_for(m.stage)
    unload_sec = unload_time_for(nxt)

    candidates = []
    for cand in slot_ok:
        eta = _predict_eta_for_pick(
            global_variable.AMRS,
            start_xy=None,
            pick_xy=m.output_port,
            drop_xy=cand.input_port,
            load_sec=load_sec,
            unload_sec=unload_sec,
            now=global_variable.now,
        )
        wip = len(cand.input_buf) + (1 if cand.processing_job else 0) + (1 if cand.waiting_done else 0)
        candidates.append((eta, wip, cand.name, cand))

    # ETA → WIP → 설비 이름 순으로 정렬해서 최적 설비 선택
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    _, _, _, drop_m = candidates[0]
    log(f"{nxt}: 입력 슬롯 여유 {drop_m.name} 선택 (ETA+WIP 기준, free {len(slot_ok)}대)")
    if not reserve_input(drop_m):
        log(f"{drop_m.name}: 입력 슬롯 선점 실패(경합). 다시 탐색/대기")
        return
    
    drop_xy = drop_m.input_port
    load_sec = load_time_for(m.stage)
    unload_sec = unload_time_for(nxt)
    res = reserve_amr(m.output_port, drop_xy, request_time=global_variable.now,
                    load_sec=load_sec, unload_sec=unload_sec, job_id=job.job_id)

    job.reserved = True
    amr = res["amr"]
    depart_at, arrive_pick, depart_pick = res["depart_at"], res["arrive_pick"], res["depart_pick"]
    arrive_drop, depart_drop = res["arrive_drop"], res["depart_drop"]
    future_start = res["future_start"]

    def go_pickup():
        log(f"{amr.name}: 픽업지({m.name}={m.output_port})로 이동 중")
        record_amr_run(amr, job, depart_at, arrive_pick, future_start, m.output_port, loaded=False)
        amr.xy = m.output_port

    def pickup_start():
        log(f"{job.job_id}: {amr.name} 적재 중 ({load_sec:.2f}s) @ {m.name}")

    def pickup_end():
        if m.output_buf is job:
            m.output_buf = None
            job.in_transit = True
            log(f"{job.job_id}: {amr.name} 적재 완료 & 출발 → {drop_xy}")
            record_amr_run(amr, job, depart_pick, arrive_drop, m.output_port, drop_xy, loaded=True)

        if m.waiting_done is not None and m.output_buf is None:
            moved = m.waiting_done; m.waiting_done = None
            m.output_buf = moved
            move_to_next_stage_from_output(m)
        try_start_processing(m)

    def drop_arrive():
        amr.xy = drop_xy
        log(f"{job.job_id}: {amr.name} 도착 (하차 대기 시작, {unload_sec:.2f}s) → {drop_xy}")

    def drop_end():
        job.in_transit = False
        job.reserved = False
        log(f"{job.job_id}: {amr.name} 하차 완료 @ {drop_m.name}")
        
        enqueue_to_machine(drop_m, job)
        release_input(drop_m)  

        _amr_pop_task(amr, job_id=job.job_id, depart_drop=res["depart_drop"])
    
        kick_dispatch_from_prev_stage(nxt)

    schedule(depart_at, go_pickup)
    schedule(arrive_pick, pickup_start)
    schedule(depart_pick, pickup_end)
    schedule(arrive_drop, drop_arrive)
    schedule(depart_drop, drop_end)

    global_variable.amr_waits.setdefault(amr.name, []).append((arrive_pick, depart_pick, job.job_id, "load", m.output_port))
    global_variable.amr_waits.setdefault(amr.name, []).append((arrive_drop, depart_drop, job.job_id, "unload", drop_xy))
    
###############################################################
''' ==== [과업 3] WIP 기반 정책 ===='''

def calc_system_wip() -> int:
    """현재 시스템 내 재공(WIP)을 대략 계산.
    총 투입 개수 - 완제품(Stocker K에 도착한 수) 로 근사."""
    total_feed = global_variable.FEED_COUNT  # generate_one_job() 호출 횟수 = 총 투입
    # FEED_COUNT = 지금까지 있는 라인에 투입된 총 Job 수
    # Stocker K(=STK-01)에 쌓인 완제품 수
    stk = global_variable.STOCKERS.get("STK-01")
    # Stocker("STK-01")에 있는 stored_jobs_A/B = 완제품 Output
    if stk is not None:
        finished_A = len(stk.list_jobs_A())
        finished_B = len(stk.list_jobs_B())
    else:
        finished_A = finished_B = 0
    finished = finished_A + finished_B # 총 완제품 수

    # 음수 방지용 max
    return max(total_feed - finished, 0) # WIP ≈ 총 투입 개수 - 완제품 개수

def calc_stage_wip(stage: str) -> int:
    """특정 공정(stage) 안에 있는 WIP 개수(버퍼 + 가공중 + waiting_done)를 계산."""
    total = 0
    for m in global_variable.MACHINES.get(stage, []):
        # input 버퍼
        total += len(m.input_buf)
        # output_buf에 job 하나 있을 수 있음
        if m.output_buf is not None:
            total += 1
        # 가공 중
        if m.processing_job is not None:
            total += 1
        # 가공 끝났지만 output 꽉 차서 대기 중
        if m.waiting_done is not None:
            total += 1
    return total


def can_release_new_job() -> bool:
    """과업 3 Release 규칙:
    - 현재 시스템 내 전체 WIP가 WIP_LIMIT 미만일 때만
    - 병목(B) 공정 WIP가 B_WIP_LIMIT 미만일 때만
    새 Job을 생성/투입 허용.
    """
    global MAX_SYS_WIP,MAX_B_WIP
        # --- (1) 남은 시간 기반 체크 추가 ---
    # SIM_END는 simulate()에서 cfg.sim_time으로 설정됨
    remaining = global_variable.SIM_END - global_variable.now
    if remaining < AVG_SYS_LT:
        log(f"[Release Check] BLOCK by time: remaining={remaining:.1f}s < AVG_SYS_LT={AVG_SYS_LT:.1f}s")
        return False

    # 1) 현재 WIP 계산
    wip   = calc_system_wip()
    b_wip = calc_stage_wip("B")

    # 2) 최대값 갱신 # 디버그 용임 마지막 확인용이용
    if wip > MAX_SYS_WIP:
        MAX_SYS_WIP = wip
    if b_wip > MAX_B_WIP:
        MAX_B_WIP = b_wip

    # 3) 투입 허용 여부 판단
    if wip >= WIP_LIMIT:
        log(f"[Release Check] BLOCK by total WIP: WIP={wip}, LIMIT={WIP_LIMIT}")
        return False

    if b_wip >= B_WIP_LIMIT:
        log(f"[Release Check] BLOCK by B WIP: B_WIP={b_wip}, LIMIT={B_WIP_LIMIT}")
        return False

    log(f"[Release Check] OK: WIP={wip} < {WIP_LIMIT}, B_WIP={b_wip} < {B_WIP_LIMIT}")
    return True

###################################################################### 과업 2+3 코드 확인

def try_dispatch_from_warehouse_to_A():
    '''원자재 창고에서 설비A(산화)로 AMR dispatch'''
    if _exists_priority_job_for_A():
        return

    next_machines = global_variable.MACHINES.get("A", [])
    if not next_machines:
        return
    slot_ok = [m for m in next_machines if has_free_input(m)]
    if not slot_ok:
        return
    
    '''여기부터 과업 3: Release(투입) 제어 추가
    WH에 재고가 없으면 새 Job을 만들어야 하는 상황 '''
    if global_variable.WAREHOUSE is None or not global_variable.WAREHOUSE.inventory:
        # 전체 WIP가 이미 limit 이상이면, 이번에는 새 Job을 생성/투입하지 않음
        if not can_release_new_job():
            # A가 놀더라도 과도한 투입을 막기 위해 그냥 리턴
            return
        # 남은 시간 + 리드타임 조건까지 통과해야 실제로 Job 생성 과업
        generate_one_job()

    # 여기까지 왔는데도 재고가 없으면 그냥 종료
    if not global_variable.WAREHOUSE.inventory:
        return

    # --- 설비 선택: ETA + WIP 기준으로 A 설비 선택 ---
    load_sec = load_time_for("WH")
    unload_sec = unload_time_for("A")

    candidates = []
    for cand in slot_ok:
        eta = _predict_eta_for_pick(
            global_variable.AMRS,
            start_xy=None,
            pick_xy=global_variable.WAREHOUSE.xy,  # WH에서 출발
            drop_xy=cand.input_port,
            load_sec=load_sec,
            unload_sec=unload_sec,
            now=global_variable.now,
        )
        wip = (
            len(cand.input_buf)
            + (1 if cand.processing_job else 0)
            + (1 if cand.waiting_done else 0)
        )
        candidates.append((eta, wip, cand.name, cand))

    # ETA → WIP → 설비 이름 순으로 정렬해서 최적 설비 선택
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    _, _, _, drop_m = candidates[0]

    log(f"A: 입력 슬롯 여유 {drop_m.name} 선택 (ETA+WIP 기준, free {len(slot_ok)}대)") # PSUH 로그 출력

########################################################################

    if not reserve_input(drop_m):
        return

    job = global_variable.WAREHOUSE.pop()
    if job is None:
        release_input(drop_m)
        return

    pick_xy = global_variable.WAREHOUSE.xy
    drop_xy = drop_m.input_port
    load_sec = load_time_for("WH")
    unload_sec = unload_time_for("A")

    res = reserve_amr(pick_xy, drop_xy, request_time=global_variable.now,
                    load_sec=load_sec, unload_sec=unload_sec, job_id=job.job_id)
    amr = res["amr"]
    depart_at, arrive_pick, depart_pick = res["depart_at"], res["arrive_pick"], res["depart_pick"]
    arrive_drop, depart_drop = res["arrive_drop"], res["depart_drop"]
    future_start = res["future_start"]

    job.reserved = True

    def go_pickup():
        log(f"{amr.name}: 픽업지(Warehouse={pick_xy})로 이동 중")
        record_amr_run(amr, job, depart_at, arrive_pick, future_start, pick_xy, loaded=False)
        amr.xy = pick_xy

    def pickup_start():
        log(f"{job.job_id}: {amr.name} 창고 적재 중 ({load_sec:.2f}s)")

    def pickup_end():
        job.in_transit = True
        log(f"{job.job_id}: {amr.name} 적재 완료 & 출발 → {drop_m.name}@{drop_xy}")
        record_amr_run(amr, job, depart_pick, arrive_drop, pick_xy, drop_xy, loaded=True)

    def drop_arrive():
        amr.xy = drop_xy
        log(f"{job.job_id}: {amr.name} A 도착 (하차 대기 시작, {unload_sec:.2f}s) → {drop_xy}")

    def drop_end():
        job.in_transit = False
        job.reserved = False
        enqueue_to_machine(drop_m, job)
        release_input(drop_m)
        try_dispatch_from_warehouse_to_A()
        _amr_pop_task(amr, job_id=job.job_id, depart_drop=res["depart_drop"])

    schedule(depart_at, go_pickup)
    schedule(arrive_pick, pickup_start)
    schedule(depart_pick, pickup_end)
    schedule(arrive_drop, drop_arrive)
    schedule(depart_drop, drop_end)

    global_variable.amr_waits.setdefault(amr.name, []).append((arrive_pick, depart_pick, job.job_id, "load", pick_xy))
    global_variable.amr_waits.setdefault(amr.name, []).append((arrive_drop, depart_drop, job.job_id, "unload", drop_xy))


def dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    '''유클리드 거리 계산'''
    return math.hypot(a[0]-b[0], a[1]-b[1])

def has_free_input(m: Machine) -> bool:
    ''''''
    return (len(m.input_buf) < m.input_capacity) and (not m.input_reserved)

def reserve_input(m: Machine) -> bool:
    """도착 전에 슬롯 홀드. 성공하면 True"""
    if has_free_input(m):
        m.input_reserved = True
        return True
    return False

def release_input(m: Machine):
    """드롭 완료 직후 혹은 가공 시작 시점에 예약 해제"""
    m.input_reserved = False

def kick_dispatch_from_prev_stage(stage: str):
    prevs = PREV_OF.get(stage, [])
    for prev in prevs:
        if prev == "WH":
            try_dispatch_from_warehouse_to_A() 
        else:
            for m_prev in global_variable.MACHINES.get(prev, []):
                move_to_next_stage_from_output(m_prev)


def _predict_eta_for_pick(amrs, start_xy, pick_xy, drop_xy, load_sec, unload_sec, now):
    """reserve 없이 ETA만 대략 예측(가장 빨리 비는 AMR 기준). 예약은 하지 않음."""
    best = float("inf")
    for a in amrs:
        depart_at = max(now, a.free_time)
        future_start = a.planned_xy if (a.planned_xy is not None and a.free_time > now) else a.xy
        t_pick = _travel_time_with_obstacle(a, future_start, pick_xy) # 장애물기반
        t_drop = _travel_time_with_obstacle(a, pick_xy, drop_xy) # 장애물기반

        eta = depart_at + t_pick + load_sec + t_drop + unload_sec
        if eta < best:
            best = eta
    return best

def select_upstream_source(prev_machines: List[Machine], # pull_from_prev_to()에서 호출
                        drop_xy: Tuple[float,float],
                        policy: str = "eta") -> Optional[Tuple[Machine, Job]]:
    """
    prev_machines 중 '지금 당장 보낼 수 있는' 소스(= output_buf에 job 있고 예약/이송중 아님)만 후보로.
    policy:
    - 'eta'      : AMR ETA + load/unload 합이 최소 (추천)
    - 'nearby'   : drop_xy와 거리가 가장 가까운 설비의 출구
    - 'oldest'   : 가장 오래된/작은 job_id(혹은 created_at) 우선
    - 'cyclemax' : cycle_idx가 큰 작업 우선(재가공 우선 처리)
    - 'wipbal'   : 해당 설비의 WIP(= input_buf + processing + waiting_done)가 큰 쪽에서 먼저 빼줌(라인 밸런싱)
    """
    cands = []
    for m in prev_machines:
        job = m.output_buf
        if job is None or job.reserved or job.in_transit:
            continue
        pick_xy = m.output_port
        
        if policy == "nearby":
            score = dist(pick_xy, drop_xy)
        elif policy == "oldest":
            try:
                num = int(job.job_id.split("-")[-1])
            except:
                num = 10**9
            score = num
        elif policy == "cyclemax":
            score = -job.cycle_idx  
        elif policy == "wipbal":
            wip = len(m.input_buf) + (1 if m.processing_job else 0) + (1 if m.waiting_done else 0)
            score = -wip 
        else: 
            load_sec = load_time_for(m.stage)
            unload_sec =  unload_time_for(next_stage_for(job, m.stage) or "STK")
            score = _predict_eta_for_pick(global_variable.AMRS, 
                                        start_xy=None, 
                                        pick_xy=pick_xy, drop_xy=drop_xy,
                                        load_sec=load_sec, unload_sec=unload_sec,
                                        now=global_variable.now)
        cands.append((score, m, job))

    if not cands:
        return None

    cands.sort(key=lambda x: (x[0], getattr(x[2], "job_id", ""), x[1].name))
    _, src_m, job = cands[0]
    return src_m, job

def pull_from_prev_to(m_next: Machine, policy: str = "eta"):
    """다음 설비 m_next의 입력 슬롯이 열렸을 때, 이전 설비들 중 하나에서 당겨오는 로직."""
    nxt = m_next.stage
    prev_stages = PREV_OF.get(nxt, [])
    prev_machines = []
    for p in prev_stages:
        if p == "WH":
            continue
        prev_machines.extend(global_variable.MACHINES.get(p, []))


    if not reserve_input(m_next):
        return  

    drop_xy = m_next.input_port
    pick = select_upstream_source(prev_machines, drop_xy, policy=policy)
    if pick is None:
        release_input(m_next)  
        return

    src_m, job = pick
    load_sec = load_time_for(src_m.stage)
    unload_sec = unload_time_for(nxt)
    res = reserve_amr(src_m.output_port, drop_xy,
                    request_time=global_variable.now,
                    load_sec=load_sec, unload_sec=unload_sec,
                    job_id=job.job_id)
    amr = res["amr"]
    depart_at, arrive_pick, depart_pick = res["depart_at"], res["arrive_pick"], res["depart_pick"]
    arrive_drop, depart_drop = res["arrive_drop"], res["depart_drop"]
    future_start = res["future_start"]
    job.reserved = True

    def go_pickup():
        log(f"{amr.name}: 픽업지({src_m.name}={src_m.output_port})로 이동 중")
        record_amr_run(amr, job, depart_at, arrive_pick, future_start, src_m.output_port, loaded=False)
        amr.xy = src_m.output_port

    def pickup_start():
        log(f"{job.job_id}: {amr.name} 적재 중 ({load_sec:.2f}s) @ {src_m.name}")

    def pickup_end():
        if src_m.output_buf is job:
            src_m.output_buf = None
            job.in_transit = True
            log(f"{job.job_id}: {amr.name} 적재 완료 & 출발 → {m_next.name}@{drop_xy}")
            record_amr_run(amr, job, depart_pick, arrive_drop, src_m.output_port, drop_xy, loaded=True)

        if src_m.waiting_done is not None and src_m.output_buf is None:
            moved = src_m.waiting_done; src_m.waiting_done = None
            src_m.output_buf = moved
            move_to_next_stage_from_output(src_m)
        try_start_processing(src_m)

    def drop_arrive():
        amr.xy = drop_xy
        log(f"{job.job_id}: {amr.name} 도착 (하차 대기 시작, {unload_sec:.2f}s) → {drop_xy}")

    def drop_end():
        job.in_transit = False
        job.reserved = False
        enqueue_to_machine(m_next, job)
        release_input(m_next)  
        _amr_pop_task(amr, job_id=job.job_id, depart_drop=res["depart_drop"])
        pull_from_prev_to(m_next, policy=policy)


    schedule(depart_at, go_pickup)
    schedule(arrive_pick, pickup_start)
    schedule(depart_pick, pickup_end)
    schedule(arrive_drop, drop_arrive)
    schedule(depart_drop, drop_end)

    global_variable.amr_waits.setdefault(amr.name, []).append((arrive_pick, depart_pick, job.job_id, "load", src_m.output_port))
    global_variable.amr_waits.setdefault(amr.name, []).append((arrive_drop, depart_drop, job.job_id, "unload", drop_xy))
###############################################################
# [과업 3-확장] 라인 상태 기반 제품 종류 선택 (ProdA / ProdB)
###############################################################

def calc_product_wip(prod: str) -> int:
    """지정한 제품(prod)의 현재 WIP 개수 근사값.
    = (해당 제품 투입 누적 개수) - (해당 제품 완제품 개수)
    """
    stk = global_variable.STOCKERS.get("STK-01")

    if prod == "ProdA":
        feed = global_variable.FEED_COUNT_A
        finished = len(stk.list_jobs_A()) if stk is not None else 0
    else:
        feed = global_variable.FEED_COUNT_B
        finished = len(stk.list_jobs_B()) if stk is not None else 0

    return max(feed - finished, 0)


def select_product_by_line_state() -> Optional[str]:
    """
    Output 균형 맞추기용 제품 선택 정책 [과업 3]
    - 완제품 + 공정 중 Lot 기준으로 쌍(A:B=1:1)이 안 맞는 정도를 계산해서 부족한 제품을 투입
    - 균형이면 FEED_SEQ(A→B→A→B...) 순서 유지
    - B 공정이 꽉 차 있으면(B_WIP_LIMIT 이상) ProdB 투입은 이번에 보류 → None
    """
    # 현재 완제품 개수
    stk = global_variable.STOCKERS.get("STK-01")
    if stk is not None:
        out_A = len(stk.list_jobs_A())
        out_B = len(stk.list_jobs_B())
    else:
        out_A = out_B = 0

    # 진행 중 WIP을 포함한 쌍 불균형 계산
    wip_A = calc_product_wip("ProdA")
    wip_B = calc_product_wip("ProdB")
    pair_done = min(out_A + wip_A, out_B + wip_B)
    unpaired_A = out_A + wip_A - pair_done
    unpaired_B = out_B + wip_B - pair_done

    # 기본 선택: 더 많이 남은 쪽을 메우는 제품을 선택
    if unpaired_A == unpaired_B:
        # 균형이면 FEED_SEQ로 번갈아 투입
        if global_variable.FEED_SEQ:
            idx = global_variable.FEED_IDX % len(global_variable.FEED_SEQ)
            chosen = global_variable.FEED_SEQ[idx]
            global_variable.FEED_IDX += 1
        else:
            chosen = "ProdA"
    elif unpaired_A > unpaired_B:
        chosen = "ProdB"
    else:
        chosen = "ProdA"

    # B 공정 병목 회피: B가 꽉 차면 이번 투입은 보류
    b_wip = calc_stage_wip("B")
    if chosen == "ProdB" and b_wip >= B_WIP_LIMIT:
        return None

    return chosen


################################################################# 과업 3-확장 수정
def generate_one_job():
    """필요 시점에 1개만 생성해서 WAREHOUSE에 넣는다.
    (제품 종류는 라인 상태 기반 select_product_by_line_state()로 결정)
    """
    # ★ 핵심: 더 이상 단순 FEED_SEQ 순환이 아니라,
    # 라인 상태(완제품 + WIP)를 보고 ProdA / ProdB 선택
    prod = select_product_by_line_state()
    if prod is None:
        # 병목(B) 회피로 이번 투입 보류
        return None
    global_variable.FEED_COUNT += 1
    if prod == "ProdA":
        global_variable.FEED_COUNT_A += 1
        j = Job(job_id=f"{prod}-{global_variable.FEED_COUNT_A:04d}",
                product=prod, max_cycles=global_variable.CURRENT_CFG.job_cycles)
    else:
        global_variable.FEED_COUNT_B += 1
        j = Job(job_id=f"{prod}-{global_variable.FEED_COUNT_B:04d}",
                product=prod, max_cycles=global_variable.CURRENT_CFG.job_cycles)
                
    j.created_at = global_variable.now    # ★ 생성 시각 기록
    global_variable.JOBS[j.job_id] = j   # ★ job 레지스트리에 등록
    global_variable.WAREHOUSE.put(j)
    log(f"원자재 생성 {j.job_id}({j.product}) → Warehouse")
    return j
####################################################################

def _exists_priority_job_for_A() -> bool:
    """E 출력에서 A로 돌아갈 수 있는 (cycle_idx>=1) 대기품이 있는지 검사"""
    for m in global_variable.MACHINES.get("E", []):
        j = m.output_buf
        if j and (not j.reserved) and (not j.in_transit):
            nxt = next_stage_for(j, m.stage)
            if nxt == "A" and getattr(j, "cycle_idx", 0) >= 1:
                return True
    return False


