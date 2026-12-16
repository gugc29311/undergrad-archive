import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from dataclasses import dataclass
from typing import Dict, List, Tuple, Set
from config import global_variable  

Grid = Tuple[int, int]  
# 시뮬레이션에서 쓰는 격자 범위 (sim_core와 맞춰줌)
GRID_X_MIN, GRID_X_MAX = 0, 60
GRID_Y_MIN, GRID_Y_MAX = 0, 20

# 다익스트라 경로 캐시 / 장애물 셀
_PATH_CACHE: Dict[Tuple[Grid, Grid], List[Grid]] = {}
_OBSTACLES: Set[Grid] | None = None

MACHINE_COLORS = {
    "A": "#f4cccc",  
    "B": "#c9daf8",  
    "C": "#d9ead3", 
    "D": "#fff2cc",  
    "E": "#ead1dc", 
}
@dataclass(frozen=True)
class Bounds:
    min_x: int; max_x: int
    min_y: int; max_y: int

EPS = 1e-6

################################################# 생성
def _set_obstacles_from_units(units):
    """
    visualization에서 쓸 장애물 셀 집합(_OBSTACLES)을
    build_blocks_by_unit()가 만든 units['cells']로부터 구성.
    설비 몸통은 막되, input/output 포트 위치는 구멍을 뚫어준다.
    """
    global _OBSTACLES, _PATH_CACHE
    obs: Set[Grid] = set()
    centers: List[Grid] = []
    
    for u in units:
        cells = u.get("cells", [])
        for x, y in cells:
            obs.add((int(x), int(y)))
            
        # 설비 중심 좌표 저장 (포트 위치 계산용)
        cx, cy = u.get("center", (None, None))
        if cx is not None:
            centers.append((int(cx), int(cy)))

    # Machine.port_offset = 2 와 동일하게 사용
    PORT_OFFSET = 2

    # 각 설비의 input / output 포트 위치는 장애물에서 제거
    for cx, cy in centers:
        holes = [
            (cx - PORT_OFFSET, cy),  # input_port 쪽
            (cx + PORT_OFFSET, cy),  # output_port 쪽
        ]
        for h in holes:
            if h in obs:
                obs.remove(h)

    _OBSTACLES = obs
    _PATH_CACHE = {}   # 새 애니메이션 시작할 때마다 캐시 초기화


def _to_grid_xy(xy: Tuple[float, float]) -> Grid: # 생성
    """
    실수 좌표 → 격자 좌표(정수)로 변환.
    AMR 포트/창고 좌표가 실수여도 격자에 맞춰서 경로를 구하기 위함.
    """
    return (int(round(xy[0])), int(round(xy[1])))


def _shortest_path_dijkstra(start: Grid, goal: Grid, obstacles: Set[Grid]) -> List[Grid]: # 생성
    """
    격자 위 Dijkstra (heapq, deque 사용 X, O(V^2) 버전).
    - 각 셀 이동 비용: 1
    - 이웃: 상/하/좌/우 4방향
    """
    if start == goal:
        return [start]

    INF = 10**9
    dist: Dict[Grid, int] = {}
    prev: Dict[Grid, Grid] = {}
    nodes: List[Grid] = []

    # 전체 그리드 셀 생성 (장애물 제외)
    for x in range(GRID_X_MIN, GRID_X_MAX + 1):
        for y in range(GRID_Y_MIN, GRID_Y_MAX + 1):
            cell = (x, y)
            # ▶ start / goal 은 무조건 그래프에 포함시키고,
            #   나머지 칸만 장애물로 막는다.
            if cell in obstacles and cell not in (start, goal):
                continue
            dist[cell] = INF
            prev[cell] = None
            nodes.append(cell)

    # 시작/목표가 장애물 안에 있으면 그냥 직선으로 처리
    if start not in dist or goal not in dist:
        return [start, goal]

    dist[start] = 0
    visited: Set[Grid] = set()

    while True:
        # 아직 방문 안 한 노드 중 dist가 가장 작은 것 선택
        u = None
        best = INF
        for v in nodes:
            if v in visited:
                continue
            d = dist.get(v, INF)
            if d < best:
                best = d
                u = v

        if u is None or best == INF:
            break
        if u == goal:
            break

        visited.add(u)
        ux, uy = u

        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            vx, vy = ux + dx, uy + dy
            v = (vx, vy)
            if v not in dist or v in visited:
                continue
            alt = dist[u] + 1
            if alt < dist[v]:
                dist[v] = alt
                prev[v] = u

    if dist.get(goal, INF) == INF:
        # 도달 불가하면 그냥 start→goal 직선
        return [start, goal]

    # 역추적해서 path 복원
    path: List[Grid] = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path


def _get_path_with_obstacle(xy0: Tuple[float, float],
                            xy1: Tuple[float, float]) -> List[Grid]:
    """
    (실수 좌표) → (격자 좌표)로 바꾼 뒤
    Dijkstra + 장애물로 최단 경로를 구해서 반환.
    같은 (start, goal)에 대해서는 캐시를 사용.
    """
    g0 = _to_grid_xy(xy0)
    g1 = _to_grid_xy(xy1)

    if _OBSTACLES is None:
        # 장애물 정보가 아직 세팅 안 되었으면 직선만 사용
        return [g0, g1]

    key = (g0, g1)
    if key in _PATH_CACHE:
        return _PATH_CACHE[key]

    path = _shortest_path_dijkstra(g0, g1, _OBSTACLES)
    if not path or len(path) <= 2:
        print("[DEBUG] straight or failed path:", g0, "->", g1)
        path = [g0, g1]

    _PATH_CACHE[key] = path
    return path

#################################################

def _segment_state(runs, t: float):
    in_seg = False
    last_e = -np.inf
    last_ld = False
    for s, e, *_rest, ld in runs:
        s = float(s); e = float(e)
        if s - EPS <= t <= e + EPS:
            in_seg = True
        if e <= t + EPS and e > last_e:
            last_e = e
            last_ld = bool(ld)
    return in_seg, last_e, last_ld


def build_blocks_by_unit(machine_positions: Dict[str, List[Tuple[int,int]]], radius: int = 1):
    units = []
    for group, centers in machine_positions.items():
        color = MACHINE_COLORS.get(group, "mistyrose")
        for i, (x, y) in enumerate(centers, start=1):
            cells = set()
            for xx in range(x - 2, x + 2):
                for yy in range(y - 1, y+1):
                    cells.add((xx, yy))
            units.append({
                "group": group,
                "idx": i,
                "center": (x, y),
                "cells": cells,
                "color": color,
            })
    return units


def infer_bounds_from_runs_and_blocks(amr_runs, blocks: Set[Grid], margin: int = 2) -> Bounds:
    xs, ys = set(), set()
    for runs in amr_runs.values():
        for s, e, job_id, frm, to, loaded in runs:
            xs.update([int(frm[0]), int(to[0])])
            ys.update([int(frm[1]), int(to[1])])
    for (x, y) in blocks:
        xs.add(int(x)); ys.add(int(y))
    if not xs: xs = {0}
    if not ys: ys = {0}
    return Bounds(min(xs)-margin, max(xs)+margin, min(ys)-margin, max(ys)+margin)
########################################################### 아래 수정
def _unify_timeline_from_runs(amr_runs, frames=300):
    """
    각 AMR run마다
    - 다익스트라 경로(path)를 구하고
    - 그 path의 각 칸(step)에 해당하는 시간들을 모두 모아서
    하나의 타임라인으로 만든다.
    """
    times = set()
    for runs in amr_runs.values():
        for s, e, _job, frm, to, _ld in runs:
            s = float(s); e = float(e)
            
            # 시간 0 또는 역순이면 그냥 시작시각만 넣고 패스
            if e <= s:
                times.add(s)
                continue
            # 이 구간의 격자 경로
            path = _get_path_with_obstacle(frm, to)
            steps = max(1, len(path) - 1)

            # 0~steps까지, 각 칸에 해당하는 시간 수집
            for k in range(steps + 1):
                rel = k / steps
                t = s + (e - s) * rel
                times.add(t)

    if not times:
        return np.array([])

    return np.array(sorted(times))
################################################################
def draw_blocks(ax, group_blocks):
    for group, blocks in group_blocks.items():
        for (x, y), color in blocks:
            ax.fill_between([x, x + 1], y, y + 1, color=color, edgecolor='k', linewidth=0.2)
            
################################################################ 아래 수정            
def _pos_loaded_at_t(runs, t: float):
    """
    주어진 시간 t에서 AMR 위치를 구할 때
    '정수 격자 경로' 위에서만 이동하게 만든 버전.
    (각 프레임에서 격자 한 칸씩만 이동)
    """
    last_xy = (0.0, 0.0); last_loaded = False
    for s, e, _job, xy0, xy1, loaded in runs:
        s, e = float(s), float(e)
        # 이 run에 해당하는 장애물 기반 최단 경로 (격자 리스트)
        path = _get_path_with_obstacle(xy0, xy1)
        end_xy = (float(path[-1][0]), float(path[-1][1]))
        # 아직 이 run이 시작하기 전이면 직전 run의 마지막 위치 유지
        if t < s:
            return last_xy, last_loaded
        # t가 이 run의 시간 구간 안에 있으면, 경로 위에서 보간
        if s <= t <= e:
            if e == s or len(path) <= 1:
                return end_xy, loaded
            total = e - s
            rel = (t - s) / total
            if rel < 0.0:
                rel = 0.0
            if rel > 1.0:
                rel = 1.0

            steps = len(path) - 1
            pos = rel * steps
            idx = int(pos)
            frac = pos - idx

            if idx >= steps:
                return end_xy, loaded

            x0, y0 = path[idx]
            x1, y1 = path[idx + 1]
            x = x0 + (x1 - x0) * frac
            y = y0 + (y1 - y0) * frac
            return (float(x), float(y)), loaded

        # t가 이 run을 완전히 지난 경우: "마지막 위치"를 현재 run 끝 위치로 갱신
        last_xy = end_xy
        last_loaded = loaded

    return last_xy, last_loaded
######################################################################
def infer_bounds_from_runs_blocks_and_points(amr_runs, blocks, extra_points=(), margin=2):
    xs, ys = set(), set()
    for runs in amr_runs.values():
        for _s, _e, _job, frm, to, _ld in runs:
            xs.update([int(frm[0]), int(to[0])])
            ys.update([int(frm[1]), int(to[1])])
    for (x, y) in blocks:
        xs.add(int(x)); ys.add(int(y))
    for (x, y) in extra_points:
        xs.add(int(x)); ys.add(int(y))
    if not xs: xs = {0}
    if not ys: ys = {0}
    return Bounds(min(xs)-margin, max(xs)+margin, min(ys)-margin, max(ys)+margin)

def animate_from_amr_runs(amr_runs,
                        interval_ms: int = 400,
                        frames: int = 400,
                        trail: bool = True,
                        machine_positions: Dict[str, List[Grid]] | None = None):
    ############################################## 설비 블록 만들고 장애물 셋 세팅
    units = build_blocks_by_unit(machine_positions)
    _set_obstacles_from_units(units)
    ##############################################

    timeline = _unify_timeline_from_runs(amr_runs, frames=frames)
    if timeline.size == 0:
        print("빈 타임라인입니다.")
        return
    X_MIN, X_MAX = 0, 60
    Y_MIN, Y_MAX = 0, 20

    wh_xy  = getattr(global_variable.WAREHOUSE, "xy", None)
    stk_xy = getattr(global_variable.STOCKERS.get("STK-01", None), "xy", None) if hasattr(global_variable, "STOCKERS") else None

    fig, ax = plt.subplots(figsize=(12, 6))

    for x in range(X_MIN, X_MAX + 1):
        ax.plot([x, x], [Y_MIN, Y_MAX], linewidth=0.3, color="lightgray", zorder=1)
    for y in range(Y_MIN, Y_MAX + 1):
        ax.plot([X_MIN, X_MAX], [y, y], linewidth=0.3, color="lightgray", zorder=1)

    draw_units(ax, units)                               
    draw_unit_outlines(ax, units, lw=2.0, color='k')    
    draw_unit_seams(ax, units, lw=1.2, color='dimgray') 
    
    if wh_xy:
        ax.scatter([wh_xy[0] - 1], [wh_xy[1] ], s=140, marker='s',
                edgecolors='k', facecolors='white', zorder=5, label="Warehouse")
        ax.text(wh_xy[0] - 1, wh_xy[1] + 1, "WH", ha='center', va='bottom', fontsize=9, zorder=6)

    if stk_xy:
        ax.scatter([stk_xy[0] + 1], [stk_xy[1]], s=160, marker='s',
                edgecolors='k', facecolors='white', zorder=5, label="STK-01")
        ax.text(stk_xy[0] + 1, stk_xy[1] + 1, "STOCKER", ha='center', va='bottom', fontsize=9, zorder=6)

    ax.set_aspect('equal', 'box')
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title("AMR Runs (Loaded=Red, Empty=Blue)")

    artists = {}
    for amr in amr_runs.keys():
        (line,) = ax.plot([], [], linewidth=2, label=amr, zorder=3)
        marker = ax.scatter([], [], s=80, zorder=4) 
        artists[amr] = {"line": line, "marker": marker, "trail_x": [], "trail_y": []}

    ax.legend(loc="upper left")

    def init():
        dr = []
        for a in artists.values():
            a["line"].set_data([], [])
            a["marker"].set_offsets(np.empty((0, 2)))
            dr.extend([a["line"], a["marker"]])
        return dr

    def update(i):
        t = float(timeline[i])
        draw_list = []
        for amr, runs in amr_runs.items():
            (x, y), loaded = _pos_loaded_at_t(runs, t)

            in_seg, last_e, last_ld = _segment_state(runs, t)


            if in_seg:
                color = "red" if loaded else "blue"
            else:

                if last_ld and np.isfinite(last_e):
                    if t >= last_e + global_variable.CURRENT_CFG.amr_unload_time - EPS:
                        color = "blue"     
                    else:
                        color = "red"      
                else:
                    color = "blue" if not loaded else "red"

            if trail:
                artists[amr]["trail_x"].append(x)
                artists[amr]["trail_y"].append(y)
                artists[amr]["line"].set_data(artists[amr]["trail_x"], artists[amr]["trail_y"])

            artists[amr]["marker"].set_offsets(np.array([[x, y]]))
            artists[amr]["marker"].set_color(color)
            draw_list.extend([artists[amr]["line"], artists[amr]["marker"]])

        ax.set_title(f"AMR Runs — t={t:.2f} (Loaded=Red, Empty=Blue)")
        return draw_list

    ani = animation.FuncAnimation(fig, update, frames=len(timeline),
                                  init_func=init, blit=False,
                                  interval=interval_ms, repeat=False,
                                  cache_frame_data=False)
    
    animate_from_amr_runs._ani_ref = ani
    plt.show()

def _build_outline_segments(cells: Set[Tuple[int, int]]):
    from collections import Counter
    def _norm_edge(p0, p1):
        return tuple(sorted((p0, p1)))
    edges = Counter()
    for (x, y) in cells:
        e1 = _norm_edge((x,   y),   (x+1, y))
        e2 = _norm_edge((x+1, y),   (x+1, y+1))
        e3 = _norm_edge((x+1, y+1), (x,   y+1))
        e4 = _norm_edge((x,   y+1), (x,   y))
        edges.update([e1, e2, e3, e4])


    outline = [edge for edge, cnt in edges.items() if cnt == 1]
    return outline


def draw_group_outlines(ax, group_blocks, lw=2.0, color='k', z=6):
    for group, blocks in group_blocks.items():

        cells = {(x, y) for (x, y), _c in blocks}
        if not cells:
            continue

        outline = _build_outline_segments(cells)
        for (x0, y0), (x1, y1) in outline:
            ax.plot([x0, x1], [y0, y1],
                    linewidth=lw, color=color, zorder=z)
def draw_units(ax, units, edge_lw_fill=0.2):
    for u in units:
        for (x, y) in u["cells"]:
            ax.fill_between([x, x+1], y, y+1,
                            color=u["color"], edgecolor='k',
                            linewidth=edge_lw_fill, zorder=2)

def draw_unit_outlines(ax, units, lw=2.0, color='k', z=6):
    for u in units:
        outline = _build_outline_segments(u["cells"])
        for (x0, y0), (x1, y1) in outline:
            ax.plot([x0, x1], [y0, y1], linewidth=lw, color=color, zorder=z)

def _norm_edge(p0, p1):
    return tuple(sorted((p0, p1)))

def draw_unit_seams(ax, units, lw=1.2, color='dimgray', z=5):
    unit_edges = []
    for uid, u in enumerate(units):
        edges = set()
        for (x, y) in u["cells"]:
            e1 = _norm_edge((x,   y),   (x+1, y))
            e2 = _norm_edge((x+1, y),   (x+1, y+1))
            e3 = _norm_edge((x+1, y+1), (x,   y+1))
            e4 = _norm_edge((x,   y+1), (x,   y))
            edges.update([e1, e2, e3, e4])
        unit_edges.append(edges)

    n = len(units)
    for i in range(n):
        for j in range(i+1, n):
            shared = unit_edges[i].intersection(unit_edges[j])
            if not shared:
                continue
            for (p0, p1) in shared:
                (x0, y0), (x1, y1) = p0, p1
                ax.plot([x0, x1], [y0, y1], linewidth=lw, color=color, zorder=z)
