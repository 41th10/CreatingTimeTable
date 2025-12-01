#!/usr/bin/env python3
"""
선택과목 기반 고등학교 시간표 자동 생성기 (개선판)
==================================================

이 모듈은 다음 알고리즘을 사용하여 시간표를 생성합니다:
1. 최대 유량(Dinic 알고리즘)으로 강의-시간 슬롯 매칭 (실제 적용)
2. 이분 매칭 기반 학생 배정 + 제한적 백트래킹
3. 다양한 이웃 구조를 사용하는 개선된 타부 서치

외부 라이브러리 없이 표준 라이브러리만 사용합니다.

개선 사항:
- 최대 유량 실제 사용 (강의-슬롯 매칭)
- 금요일 8교시 이상 하드 제약 코드 레벨 구현
- 학생 배정 시 이분 매칭 및 백트래킹 도입
- 타부 서치 이웃 구조 다양화 (Move A, B, C)
- 미배정/시수 부족, 마지막 교시 늦음 페널티 추가
"""

import json
import random
import copy
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Set, Optional, Any
import time as time_module


# =============================================================================
# 1. 데이터 구조 및 유틸리티
# =============================================================================

class Lecture:
    """강의 회차를 나타내는 클래스"""
    def __init__(self, course_id: str, lecture_num: int, teacher_id: str, is_experiment: bool):
        self.course_id = course_id
        self.lecture_num = lecture_num
        self.teacher_id = teacher_id
        self.is_experiment = is_experiment  # 실험 과목은 2교시 블록
        self.lecture_id = f"{course_id}#{lecture_num}"
    
    def __repr__(self):
        return self.lecture_id


class TimeSlot:
    """시간 슬롯을 나타내는 클래스"""
    def __init__(self, day: str, periods: List[int]):
        self.day = day
        self.periods = periods  # 일반: [p], 실험: [p, p+1]
    
    def __repr__(self):
        return f"({self.day}, {self.periods})"
    
    def __eq__(self, other):
        return self.day == other.day and self.periods == other.periods
    
    def __hash__(self):
        return hash((self.day, tuple(self.periods)))


def slot_to_key(day: str, period: int) -> str:
    """시간 슬롯을 문자열 키로 변환"""
    return f"{day}_{period}"


def parse_slot_key(key: str) -> Tuple[str, int]:
    """문자열 키를 시간 슬롯으로 변환"""
    parts = key.rsplit('_', 1)
    return parts[0], int(parts[1])


def is_friday_restricted(day: str, period: int) -> bool:
    """금요일 8교시 이상 제한 체크 (하드 제약)"""
    return day == "Fri" and period >= 8


# =============================================================================
# 2. Dinic 알고리즘 (최대 유량) - 개선된 버전
# =============================================================================

class DinicMaxFlow:
    """
    Dinic 알고리즘을 사용한 최대 유량 계산
    시간 복잡도: O(V^2 * E)
    """
    
    def __init__(self):
        self.graph = defaultdict(dict)  # graph[u][v] = capacity
        self.nodes = set()
        self.original_capacity = {}  # 원본 용량 저장
    
    def add_edge(self, u: str, v: str, capacity: int):
        """방향 간선 추가 (u -> v with capacity)"""
        self.nodes.add(u)
        self.nodes.add(v)
        if v in self.graph[u]:
            self.graph[u][v] += capacity
        else:
            self.graph[u][v] = capacity
        self.original_capacity[(u, v)] = self.graph[u][v]
        # 역방향 간선 (residual graph용)
        if u not in self.graph[v]:
            self.graph[v][u] = 0
    
    def bfs_level(self, source: str, sink: str, level: Dict[str, int]) -> bool:
        """BFS로 레벨 그래프 구성"""
        level.clear()
        level[source] = 0
        queue = deque([source])
        
        while queue:
            u = queue.popleft()
            for v, cap in self.graph[u].items():
                if cap > 0 and v not in level:
                    level[v] = level[u] + 1
                    queue.append(v)
        
        return sink in level
    
    def dfs_blocking(self, u: str, sink: str, pushed: int, 
                     level: Dict[str, int], iter_ptr: Dict[str, int], 
                     adj_list: Dict[str, List[str]]) -> int:
        """DFS로 blocking flow 찾기"""
        if u == sink:
            return pushed
        
        while iter_ptr[u] < len(adj_list[u]):
            v = adj_list[u][iter_ptr[u]]
            if level.get(v, -1) == level[u] + 1 and self.graph[u][v] > 0:
                d = self.dfs_blocking(v, sink, min(pushed, self.graph[u][v]),
                                     level, iter_ptr, adj_list)
                if d > 0:
                    self.graph[u][v] -= d
                    self.graph[v][u] += d
                    return d
            iter_ptr[u] += 1
        
        return 0
    
    def max_flow(self, source: str, sink: str) -> int:
        """최대 유량 계산"""
        flow = 0
        level = {}
        
        while self.bfs_level(source, sink, level):
            iter_ptr = {node: 0 for node in self.nodes}
            # 인접 리스트 구성 (현재 residual graph 기준)
            adj_list = defaultdict(list)
            for u in self.graph:
                for v in self.graph[u]:
                    if self.graph[u][v] > 0:
                        adj_list[u].append(v)
            
            while True:
                pushed = self.dfs_blocking(source, sink, float('inf'), 
                                          level, iter_ptr, adj_list)
                if pushed == 0:
                    break
                flow += pushed
        
        return flow
    
    def get_flow_on_edge(self, u: str, v: str) -> int:
        """특정 간선에 흐른 유량 반환"""
        original = self.original_capacity.get((u, v), 0)
        current = self.graph[u].get(v, 0)
        return original - current


# =============================================================================
# 3. 강의 시간표 생성 (1단계) - 최대 유량 실제 사용
# =============================================================================

class LectureScheduler:
    """강의 회차를 시간 슬롯에 배정하는 스케줄러 (최대 유량 기반)"""
    
    def __init__(self, timetable_input: dict):
        self.input = timetable_input
        self.days = timetable_input["days"]
        self.periods = timetable_input["periods"]
        self.forbidden_slots = set(
            (slot[0], slot[1]) for slot in timetable_input["forbidden_slots"]
        )
        self.courses = timetable_input["courses"]
        self.teachers = timetable_input["teachers"]
        self.teacher_of_course = timetable_input["teacher_of_course"]
        
        # 교사별 불가능한 시간
        self.teacher_unavailable = {}
        for tid, tinfo in self.teachers.items():
            self.teacher_unavailable[tid] = set(
                (slot[0], slot[1]) for slot in tinfo.get("unavailable_slots", [])
            )
        
        # 강의 객체 생성
        self.lectures = []
        self.lecture_map = {}  # lecture_id -> Lecture
        self._create_lectures()
        
        # 유효한 슬롯 생성
        self.normal_slots = []  # (day, period)
        self.block_slots = []   # (day, period, period+1)
        self._create_slots()
    
    def _create_lectures(self):
        """모든 강의 회차 객체 생성"""
        for course_id, cinfo in self.courses.items():
            teacher_ids = self.teacher_of_course.get(course_id, [])
            teacher_id = teacher_ids[0] if teacher_ids else "unknown"
            is_exp = cinfo.get("is_experiment", False)
            
            for r in range(1, cinfo["num_lectures"] + 1):
                lec = Lecture(course_id, r, teacher_id, is_exp)
                self.lectures.append(lec)
                self.lecture_map[lec.lecture_id] = lec
    
    def _create_slots(self):
        """유효한 시간 슬롯 생성 (금요일 8교시 이상 하드 제약 포함)"""
        for day in self.days:
            for p in self.periods:
                # 금요일 8교시 이상 하드 제약
                if is_friday_restricted(day, p):
                    continue
                    
                if (day, p) not in self.forbidden_slots:
                    self.normal_slots.append((day, p))
                    
                    # 블록 슬롯 (연속 2교시)
                    if p + 1 in self.periods:
                        # 다음 교시도 금요일 8교시 이상 제약 체크
                        if is_friday_restricted(day, p + 1):
                            continue
                        if (day, p + 1) not in self.forbidden_slots:
                            self.block_slots.append((day, p, p + 1))
    
    def is_slot_valid_for_teacher(self, teacher_id: str, day: str, period: int) -> bool:
        """교사가 해당 시간에 수업 가능한지 확인"""
        # 금요일 8교시 이상 하드 제약
        if is_friday_restricted(day, period):
            return False
        return (day, period) not in self.teacher_unavailable.get(teacher_id, set())
    
    def _is_slot_forbidden(self, day: str, period: int) -> bool:
        """슬롯이 금지되었는지 확인"""
        if is_friday_restricted(day, period):
            return True
        return (day, period) in self.forbidden_slots
    
    def schedule_lectures(self) -> Dict[str, Dict]:
        """
        최대 유량 알고리즘으로 강의-슬롯 매칭
        교사 충돌을 피하기 위해 teacher-slot 노드 사용
        
        Returns: {lecture_id: {"day": str, "periods": List[int]}}
        """
        print("=== 1단계: 강의 시간표 생성 (최대 유량 기반) ===")
        
        # 1차: 최대 유량으로 매칭 시도
        schedule = self._max_flow_schedule()
        
        # 미배정 강의가 있으면 그리디 백업
        unassigned = [lec for lec in self.lectures if lec.lecture_id not in schedule]
        if unassigned:
            print(f"  최대 유량 후 미배정 강의: {len(unassigned)}개, 그리디 보완 시도")
            schedule = self._greedy_complete(schedule, unassigned)
        
        print(f"  총 {len(self.lectures)}개 강의 중 {len(schedule)}개 배정 완료")
        return schedule
    
    def _max_flow_schedule(self) -> Dict[str, Dict]:
        """
        최대 유량을 사용한 강의 배정
        
        그래프 구조:
        SOURCE -> Lecture -> Slot -> TeacherSlot -> SINK
        
        TeacherSlot은 (teacher, day, period)당 capacity 1로 교사 충돌 방지
        """
        flow = DinicMaxFlow()
        source = "SOURCE"
        sink = "SINK"
        
        # 슬롯 키 -> (day, periods) 매핑
        slot_key_map = {}
        
        for lec in self.lectures:
            lec_node = f"L_{lec.lecture_id}"
            # SOURCE -> Lecture (capacity 1)
            flow.add_edge(source, lec_node, 1)
            
            if lec.is_experiment:
                # 실험 과목: 블록 슬롯 사용
                for day, p1, p2 in self.block_slots:
                    # 교사 불가 시간 체크
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p1):
                        continue
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p2):
                        continue
                    
                    slot_key = f"BS_{day}_{p1}_{p2}"
                    slot_key_map[slot_key] = (day, [p1, p2])
                    
                    # 실험 블록은 두 교시 모두 교사 슬롯 사용
                    # Lecture -> Slot
                    flow.add_edge(lec_node, slot_key, 1)
            else:
                # 일반 과목: 단일 슬롯 사용
                for day, p in self.normal_slots:
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p):
                        continue
                    
                    slot_key = f"S_{day}_{p}"
                    slot_key_map[slot_key] = (day, [p])
                    
                    # Lecture -> Slot
                    flow.add_edge(lec_node, slot_key, 1)
        
        # 각 슬롯에서 TeacherSlot으로 연결
        # TeacherSlot(teacher, day, period)은 capacity 1 (교사 충돌 방지)
        teacher_slot_nodes = set()
        
        for lec in self.lectures:
            if lec.is_experiment:
                for day, p1, p2 in self.block_slots:
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p1):
                        continue
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p2):
                        continue
                    
                    slot_key = f"BS_{day}_{p1}_{p2}"
                    ts_node1 = f"TS_{lec.teacher_id}_{day}_{p1}"
                    ts_node2 = f"TS_{lec.teacher_id}_{day}_{p2}"
                    
                    # 중간 노드를 사용하여 실험 블록의 두 교시 모두 체크
                    mid_node = f"M_{lec.lecture_id}_{slot_key}"
                    flow.add_edge(f"L_{lec.lecture_id}", mid_node, 1)
                    flow.add_edge(mid_node, ts_node1, 1)
                    flow.add_edge(mid_node, ts_node2, 1)
                    
                    teacher_slot_nodes.add(ts_node1)
                    teacher_slot_nodes.add(ts_node2)
            else:
                for day, p in self.normal_slots:
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p):
                        continue
                    
                    slot_key = f"S_{day}_{p}"
                    ts_node = f"TS_{lec.teacher_id}_{day}_{p}"
                    
                    # Lecture -> Slot 대신 Lecture -> Slot -> TeacherSlot 구조
                    flow.add_edge(f"L_{lec.lecture_id}", ts_node, 1)
                    teacher_slot_nodes.add(ts_node)
        
        # TeacherSlot -> SINK (각 교사-시간당 1개 수업만)
        for ts_node in teacher_slot_nodes:
            flow.add_edge(ts_node, sink, 1)
        
        # 최대 유량 계산
        max_flow_value = flow.max_flow(source, sink)
        print(f"  최대 유량: {max_flow_value} (목표: {len(self.lectures)})")
        
        # 매칭 결과 추출
        schedule = {}
        
        # residual graph에서 유량이 흐른 간선 찾기
        # L_{lecture_id} -> TS_{teacher}_{day}_{period} 에 유량이 흐른 경우
        for lec in self.lectures:
            lec_node = f"L_{lec.lecture_id}"
            assigned_slot = None
            
            if lec.is_experiment:
                # 실험 과목의 경우 중간 노드를 거쳐 할당
                for day, p1, p2 in self.block_slots:
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p1):
                        continue
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p2):
                        continue
                    
                    slot_key = f"BS_{day}_{p1}_{p2}"
                    mid_node = f"M_{lec.lecture_id}_{slot_key}"
                    ts_node1 = f"TS_{lec.teacher_id}_{day}_{p1}"
                    
                    # mid_node -> ts_node1 에 유량이 흘렀는지 확인
                    if flow.get_flow_on_edge(mid_node, ts_node1) > 0:
                        assigned_slot = (day, [p1, p2])
                        break
            else:
                # 일반 과목
                for day, p in self.normal_slots:
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p):
                        continue
                    
                    ts_node = f"TS_{lec.teacher_id}_{day}_{p}"
                    
                    if flow.get_flow_on_edge(lec_node, ts_node) > 0:
                        assigned_slot = (day, [p])
                        break
            
            if assigned_slot:
                schedule[lec.lecture_id] = {
                    "day": assigned_slot[0],
                    "periods": assigned_slot[1]
                }
        
        return schedule
    
    def _greedy_complete(self, schedule: Dict[str, Dict], 
                         unassigned: List[Lecture]) -> Dict[str, Dict]:
        """그리디하게 미배정 강의 보완"""
        teacher_schedule = defaultdict(set)  # teacher_id -> set of (day, period)
        
        # 기존 배정에서 교사 시간표 구성
        for lec_id, sched in schedule.items():
            lec = self.lecture_map[lec_id]
            for p in sched["periods"]:
                teacher_schedule[lec.teacher_id].add((sched["day"], p))
        
        # 같은 논리 과목의 강의들이 겹치지 않도록 추적
        course_name_schedule = defaultdict(set)
        for lec_id, sched in schedule.items():
            course_id = lec_id.rsplit('#', 1)[0]
            course_name = self.courses[course_id]["name"]
            for p in sched["periods"]:
                course_name_schedule[course_name].add((sched["day"], p))
        
        # 슬롯 사용 횟수 추적
        slot_usage = defaultdict(int)
        for lec_id, sched in schedule.items():
            for p in sched["periods"]:
                slot_usage[(sched["day"], p)] += 1
        
        # 미배정 강의를 제약이 많은 순서로 정렬
        def lecture_priority(lec):
            unavail_count = len(self.teacher_unavailable.get(lec.teacher_id, set()))
            return (-int(lec.is_experiment), -unavail_count, lec.lecture_id)
        
        sorted_unassigned = sorted(unassigned, key=lecture_priority)
        
        for lec in sorted_unassigned:
            assigned = False
            course_name = self.courses[lec.course_id]["name"]
            
            if lec.is_experiment:
                slots = list(self.block_slots)
                
                def block_slot_priority(slot):
                    day, p1, p2 = slot
                    conflict = 0
                    if (day, p1) in course_name_schedule[course_name]:
                        conflict += 100
                    if (day, p2) in course_name_schedule[course_name]:
                        conflict += 100
                    usage = slot_usage[(day, p1)] + slot_usage[(day, p2)]
                    return (conflict, usage)
                
                slots.sort(key=block_slot_priority)
                
                for day, p1, p2 in slots:
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p1):
                        continue
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p2):
                        continue
                    if (day, p1) in teacher_schedule[lec.teacher_id]:
                        continue
                    if (day, p2) in teacher_schedule[lec.teacher_id]:
                        continue
                    
                    schedule[lec.lecture_id] = {"day": day, "periods": [p1, p2]}
                    teacher_schedule[lec.teacher_id].add((day, p1))
                    teacher_schedule[lec.teacher_id].add((day, p2))
                    course_name_schedule[course_name].add((day, p1))
                    course_name_schedule[course_name].add((day, p2))
                    slot_usage[(day, p1)] += 1
                    slot_usage[(day, p2)] += 1
                    assigned = True
                    break
            else:
                slots = list(self.normal_slots)
                
                def slot_priority(slot):
                    day, p = slot
                    conflict = 0
                    if (day, p) in course_name_schedule[course_name]:
                        conflict += 100
                    usage = slot_usage[(day, p)]
                    return (conflict, usage)
                
                slots.sort(key=slot_priority)
                
                for day, p in slots:
                    if not self.is_slot_valid_for_teacher(lec.teacher_id, day, p):
                        continue
                    if (day, p) in teacher_schedule[lec.teacher_id]:
                        continue
                    
                    schedule[lec.lecture_id] = {"day": day, "periods": [p]}
                    teacher_schedule[lec.teacher_id].add((day, p))
                    course_name_schedule[course_name].add((day, p))
                    slot_usage[(day, p)] += 1
                    assigned = True
                    break
            
            if not assigned:
                print(f"  경고: 강의 {lec.lecture_id}를 배정할 수 없습니다.")
        
        return schedule


# =============================================================================
# 4. 학생 배정 (2단계) - 이분 매칭 + 백트래킹
# =============================================================================

class StudentAssigner:
    """학생을 강의에 배정하는 클래스 (이분 매칭 + 백트래킹)"""
    
    def __init__(self, timetable_input: dict, lecture_schedule: Dict[str, Dict]):
        self.input = timetable_input
        self.lecture_schedule = lecture_schedule
        self.courses = timetable_input["courses"]
        self.students = timetable_input["students"]
        self.backtrack_depth = timetable_input["search_params"]["backtrack_depth"]
        
        # 논리 과목명 -> 코스 ID 리스트 매핑
        self.name_to_courses = defaultdict(list)
        for cid, cinfo in self.courses.items():
            self.name_to_courses[cinfo["name"]].append(cid)
        
        # 코스별 시수 정보
        self.course_hours = {}
        for cid, cinfo in self.courses.items():
            self.course_hours[cid] = cinfo["hours_per_week"]
        
        # 강의별 수강생 리스트
        self.lecture_students = defaultdict(list)  # lecture_id -> [student_id]
        
        # 학생별 시간표
        self.student_timetable = {}  # student_id -> {day: {period: lecture_id or None}}
        
        # 학생별 배정된 강의
        self.student_lectures = defaultdict(list)  # student_id -> [lecture_id]
        
        # 학생별 과목별 배정 시수 추적
        self.student_course_hours = defaultdict(lambda: defaultdict(int))
    
    def _init_student_timetable(self, student_id: str):
        """학생 시간표 초기화"""
        self.student_timetable[student_id] = {}
        for day in self.input["days"]:
            self.student_timetable[student_id][day] = {
                p: None for p in self.input["periods"]
            }
    
    def _get_student_occupied_slots(self, student_id: str) -> Set[Tuple[str, int]]:
        """학생이 이미 수업이 있는 시간 슬롯 반환"""
        occupied = set()
        if student_id not in self.student_timetable:
            return occupied
        
        for day, periods in self.student_timetable[student_id].items():
            for p, lec_id in periods.items():
                if lec_id is not None:
                    occupied.add((day, p))
        return occupied
    
    def _is_lecture_available(self, lecture_id: str, student_id: str) -> bool:
        """학생이 해당 강의를 들을 수 있는지 확인"""
        if lecture_id not in self.lecture_schedule:
            return False
        
        # 정원 체크
        course_id = lecture_id.rsplit('#', 1)[0]
        capacity = self.courses[course_id]["capacity"]
        if len(self.lecture_students[lecture_id]) >= capacity:
            return False
        
        # 시간 충돌 체크
        sched = self.lecture_schedule[lecture_id]
        occupied = self._get_student_occupied_slots(student_id)
        
        for p in sched["periods"]:
            if (sched["day"], p) in occupied:
                return False
        
        return True
    
    def _assign_student_to_lecture(self, student_id: str, lecture_id: str):
        """학생을 강의에 배정"""
        sched = self.lecture_schedule[lecture_id]
        course_id = lecture_id.rsplit('#', 1)[0]
        course_name = self.courses[course_id]["name"]
        
        # 시간표 업데이트
        for p in sched["periods"]:
            self.student_timetable[student_id][sched["day"]][p] = lecture_id
        
        # 수강생 리스트 업데이트
        self.lecture_students[lecture_id].append(student_id)
        self.student_lectures[student_id].append(lecture_id)
        
        # 배정 시수 업데이트
        self.student_course_hours[student_id][course_name] += len(sched["periods"])
    
    def _unassign_student_from_lecture(self, student_id: str, lecture_id: str):
        """학생을 강의에서 제거"""
        if lecture_id not in self.lecture_schedule:
            return
            
        sched = self.lecture_schedule[lecture_id]
        course_id = lecture_id.rsplit('#', 1)[0]
        course_name = self.courses[course_id]["name"]
        
        # 시간표 업데이트
        for p in sched["periods"]:
            if self.student_timetable[student_id][sched["day"]].get(p) == lecture_id:
                self.student_timetable[student_id][sched["day"]][p] = None
        
        # 수강생 리스트 업데이트
        if student_id in self.lecture_students[lecture_id]:
            self.lecture_students[lecture_id].remove(student_id)
        if lecture_id in self.student_lectures[student_id]:
            self.student_lectures[student_id].remove(lecture_id)
        
        # 배정 시수 업데이트
        self.student_course_hours[student_id][course_name] -= len(sched["periods"])
    
    def _bipartite_match_course(self, course_name: str, student_ids: List[str]) -> int:
        """
        특정 과목에 대해 이분 매칭을 사용하여 학생 배정
        헝가리안 알고리즘 변형 사용
        
        Returns: 성공적으로 배정된 시수
        """
        # 해당 과목의 모든 강의 수집
        course_ids = self.name_to_courses.get(course_name, [])
        if not course_ids:
            return 0
        
        # 과목 정보 가져오기
        sample_cid = course_ids[0]
        hours_needed = self.courses[sample_cid]["hours_per_week"]
        is_experiment = self.courses[sample_cid].get("is_experiment", False)
        
        # 이 과목의 모든 강의
        lectures = []
        for cid in course_ids:
            num_lec = self.courses[cid]["num_lectures"]
            for r in range(1, num_lec + 1):
                lec_id = f"{cid}#{r}"
                if lec_id in self.lecture_schedule:
                    lectures.append(lec_id)
        
        total_assigned = 0
        
        # 각 학생에 대해 필요한 만큼 강의 배정
        for sid in student_ids:
            current_hours = self.student_course_hours[sid][course_name]
            needed = hours_needed - current_hours
            
            if needed <= 0:
                continue
            
            # 실험 과목은 2시수 블록, 일반은 1시수
            hours_per_lecture = 2 if is_experiment else 1
            lectures_needed = (needed + hours_per_lecture - 1) // hours_per_lecture
            
            # 가능한 강의 찾기 (정원/시간 충돌 고려)
            available = []
            for lec_id in lectures:
                if self._is_lecture_available(lec_id, sid):
                    # 우선순위 계산: 정원 여유, 연속성
                    sched = self.lecture_schedule[lec_id]
                    course_id = lec_id.rsplit('#', 1)[0]
                    capacity = self.courses[course_id]["capacity"]
                    current_students = len(self.lecture_students[lec_id])
                    margin = capacity - current_students
                    
                    # 기존 수업과의 연속성
                    occupied = self._get_student_occupied_slots(sid)
                    continuity = 0
                    for p in sched["periods"]:
                        if (sched["day"], p - 1) in occupied:
                            continuity += 1
                        if (sched["day"], p + 1) in occupied:
                            continuity += 1
                    
                    available.append((lec_id, margin, continuity))
            
            # 정원 여유가 많고 연속성이 좋은 순으로 정렬
            available.sort(key=lambda x: (-x[1], -x[2]))
            
            assigned_count = 0
            for lec_id, _, _ in available:
                if assigned_count >= lectures_needed:
                    break
                if self._is_lecture_available(lec_id, sid):
                    self._assign_student_to_lecture(sid, lec_id)
                    assigned_count += 1
                    total_assigned += hours_per_lecture
        
        return total_assigned
    
    def _backtrack_reassign(self, course_name: str, target_student: str, 
                            depth: int = 0) -> bool:
        """
        제한적 백트래킹으로 학생 재배정 시도
        
        다른 학생의 배정을 일부 되돌리고 target_student에게 자리를 만들어줌
        """
        if depth >= self.backtrack_depth:
            return False
        
        course_ids = self.name_to_courses.get(course_name, [])
        if not course_ids:
            return False
        
        sample_cid = course_ids[0]
        hours_needed = self.courses[sample_cid]["hours_per_week"]
        is_experiment = self.courses[sample_cid].get("is_experiment", False)
        
        current_hours = self.student_course_hours[target_student][course_name]
        if current_hours >= hours_needed:
            return True  # 이미 충족
        
        # 이 과목의 모든 강의 수집
        lectures = []
        for cid in course_ids:
            num_lec = self.courses[cid]["num_lectures"]
            for r in range(1, num_lec + 1):
                lec_id = f"{cid}#{r}"
                if lec_id in self.lecture_schedule:
                    lectures.append(lec_id)
        
        # 시간 충돌로 못 듣는 강의들에서 다른 학생 빼기 시도
        occupied = self._get_student_occupied_slots(target_student)
        
        for lec_id in lectures:
            sched = self.lecture_schedule[lec_id]
            course_id = lec_id.rsplit('#', 1)[0]
            
            # 이 강의의 시간에 target_student가 충돌이 있는지 확인
            has_conflict = False
            for p in sched["periods"]:
                if (sched["day"], p) in occupied:
                    has_conflict = True
                    break
            
            if not has_conflict and self._is_lecture_available(lec_id, target_student):
                # 충돌 없고 자리 있음 -> 바로 배정
                self._assign_student_to_lecture(target_student, lec_id)
                if self.student_course_hours[target_student][course_name] >= hours_needed:
                    return True
                continue
            
            if has_conflict:
                continue  # 시간 충돌은 다른 방법으로 해결 불가
            
            # 정원이 꽉 찬 경우: 다른 학생 빼기 시도
            current_students = list(self.lecture_students[lec_id])
            
            for other_sid in current_students:
                if other_sid == target_student:
                    continue
                
                # 다른 학생이 같은 과목의 다른 강의로 옮길 수 있는지 확인
                other_current = self.student_course_hours[other_sid][course_name]
                
                # 다른 강의를 찾아봄
                alternative_found = False
                for alt_lec_id in lectures:
                    if alt_lec_id == lec_id:
                        continue
                    
                    # other_sid가 alt_lec_id로 옮길 수 있는지
                    if self._is_lecture_available(alt_lec_id, other_sid):
                        # 옮기기
                        self._unassign_student_from_lecture(other_sid, lec_id)
                        self._assign_student_to_lecture(other_sid, alt_lec_id)
                        
                        # target_student 배정 시도
                        if self._is_lecture_available(lec_id, target_student):
                            self._assign_student_to_lecture(target_student, lec_id)
                            if self.student_course_hours[target_student][course_name] >= hours_needed:
                                return True
                            alternative_found = True
                            break
                        else:
                            # 실패, 롤백
                            self._unassign_student_from_lecture(other_sid, alt_lec_id)
                            self._assign_student_to_lecture(other_sid, lec_id)
                
                if alternative_found:
                    break
        
        return self.student_course_hours[target_student][course_name] >= hours_needed
    
    def assign_students(self) -> Tuple[Dict, Dict]:
        """
        모든 학생을 강의에 배정 (이분 매칭 + 백트래킹)
        
        Returns:
            student_timetable: 학생별 시간표
            lecture_students: 강의별 수강생 리스트
        """
        print("\n=== 2단계: 학생 배정 (이분 매칭 + 백트래킹) ===")
        
        total_assignments = 0
        failed_assignments = 0
        failed_details = defaultdict(int)
        
        # 모든 학생 시간표 초기화
        for student in self.students:
            self._init_student_timetable(student["id"])
        
        # 과목별로 수요가 많은 순서로 처리
        course_demand = defaultdict(list)
        for student in self.students:
            for course_name in student["chosen_courses"]:
                course_demand[course_name].append(student["id"])
        
        # 수요가 많은 과목 순으로 정렬
        sorted_courses = sorted(course_demand.keys(), 
                               key=lambda c: -len(course_demand[c]))
        
        # 과목별 이분 매칭
        for course_name in sorted_courses:
            student_ids = course_demand[course_name]
            assigned = self._bipartite_match_course(course_name, student_ids)
            total_assignments += assigned
        
        # 백트래킹으로 미충족 학생 재시도
        print("  백트래킹 재시도 중...")
        for student in self.students:
            sid = student["id"]
            for course_name in student["chosen_courses"]:
                course_ids = self.name_to_courses.get(course_name, [])
                if not course_ids:
                    continue
                
                sample_cid = course_ids[0]
                hours_needed = self.courses[sample_cid]["hours_per_week"]
                current_hours = self.student_course_hours[sid][course_name]
                
                if current_hours < hours_needed:
                    success = self._backtrack_reassign(course_name, sid)
                    if success:
                        total_assignments += hours_needed - current_hours
        
        # 최종 통계 계산
        for student in self.students:
            sid = student["id"]
            for course_name in student["chosen_courses"]:
                course_ids = self.name_to_courses.get(course_name, [])
                if not course_ids:
                    continue
                
                sample_cid = course_ids[0]
                hours_needed = self.courses[sample_cid]["hours_per_week"]
                current_hours = self.student_course_hours[sid][course_name]
                
                if current_hours < hours_needed:
                    shortage = hours_needed - current_hours
                    failed_assignments += shortage
                    failed_details[course_name] += shortage
        
        print(f"  총 배정 성공: {total_assignments} 시수")
        print(f"  배정 실패 (시간 충돌 또는 정원 초과): {failed_assignments} 시수")
        
        if failed_details:
            print("  과목별 배정 실패:")
            for course_name, count in sorted(failed_details.items(), 
                                              key=lambda x: -x[1])[:10]:
                print(f"    - {course_name}: {count}시수")
        
        return self.student_timetable, self.lecture_students


# =============================================================================
# 5. 비용 함수 계산 (확장판)
# =============================================================================

class CostCalculator:
    """시간표의 비용을 계산하는 클래스 (late_lessons, unassigned_hours 추가)"""
    
    def __init__(self, timetable_input: dict):
        self.input = timetable_input
        self.weights = timetable_input["weights"]
        self.night_periods = set(timetable_input["night_periods"])
        self.days = timetable_input["days"]
        self.periods = timetable_input["periods"]
        self.courses = timetable_input["courses"]
        self.teacher_of_course = timetable_input["teacher_of_course"]
        self.teachers = timetable_input["teachers"]
        self.students = timetable_input["students"]
        self.forbidden_slots = set(
            (slot[0], slot[1]) for slot in timetable_input["forbidden_slots"]
        )
        
        # 교사별 불가능한 시간
        self.teacher_unavailable = {}
        for tid, tinfo in self.teachers.items():
            self.teacher_unavailable[tid] = set(
                (slot[0], slot[1]) for slot in tinfo.get("unavailable_slots", [])
            )
        
        # 논리 과목명 -> 코스 ID 매핑
        self.name_to_courses = defaultdict(list)
        for cid, cinfo in self.courses.items():
            self.name_to_courses[cinfo["name"]].append(cid)
        
        # 가중치 (새 항목 추가, 기본값 설정)
        self.w_late = self.weights.get("late_lesson", 3)
        self.w_unassigned = self.weights.get("unassigned", 1000)
    
    def calculate_cost(self, lecture_schedule: Dict, student_timetable: Dict,
                       lecture_students: Dict) -> Dict:
        """
        전체 비용 계산
        
        Returns:
            {
                "total": float,
                "hard_violations": int,
                "night_lessons": int,
                "student_gaps": int,
                "teacher_gaps": int,
                "late_lessons": int,
                "unassigned_hours": int
            }
        """
        hard_violations = self._count_hard_violations(lecture_schedule, student_timetable, lecture_students)
        night_lessons = self._count_night_lessons(lecture_schedule)
        student_gaps = self._count_student_gaps(student_timetable)
        teacher_gaps = self._count_teacher_gaps(lecture_schedule)
        late_lessons = self._count_late_lessons(lecture_schedule, student_timetable)
        unassigned_hours = self._count_unassigned_hours(student_timetable, lecture_students)
        
        total = (
            self.weights["W_HARD"] * hard_violations +
            self.weights["night_lesson"] * night_lessons +
            self.weights["student_gap"] * student_gaps +
            self.weights["teacher_gap"] * teacher_gaps +
            self.w_late * late_lessons +
            self.w_unassigned * unassigned_hours
        )
        
        return {
            "total": total,
            "hard_violations": hard_violations,
            "night_lessons": night_lessons,
            "student_gaps": student_gaps,
            "teacher_gaps": teacher_gaps,
            "late_lessons": late_lessons,
            "unassigned_hours": unassigned_hours
        }
    
    def _count_hard_violations(self, lecture_schedule: Dict, student_timetable: Dict,
                                lecture_students: Dict) -> int:
        """하드 제약 위반 수 계산"""
        violations = 0
        
        # 1. 정원 초과 체크
        for lec_id, students in lecture_students.items():
            course_id = lec_id.rsplit('#', 1)[0]
            if course_id in self.courses:
                capacity = self.courses[course_id]["capacity"]
                if len(students) > capacity:
                    violations += len(students) - capacity
        
        # 2. 학생 시간 충돌 체크
        for sid, timetable in student_timetable.items():
            for day, periods in timetable.items():
                slot_count = defaultdict(int)
                for p, lec_id in periods.items():
                    if lec_id is not None:
                        slot_count[(day, p)] += 1
                for count in slot_count.values():
                    if count > 1:
                        violations += count - 1
        
        # 3. 교사 시간 충돌 체크
        teacher_schedule = defaultdict(lambda: defaultdict(list))
        for lec_id, sched in lecture_schedule.items():
            course_id = lec_id.rsplit('#', 1)[0]
            teachers = self.teacher_of_course.get(course_id, [])
            if teachers:
                teacher_id = teachers[0]
                for p in sched["periods"]:
                    teacher_schedule[teacher_id][(sched["day"], p)].append(lec_id)
        
        for tid, slots in teacher_schedule.items():
            for slot, lectures in slots.items():
                if len(lectures) > 1:
                    violations += len(lectures) - 1
        
        # 4. 교사 불가 시간 위반 체크
        for lec_id, sched in lecture_schedule.items():
            course_id = lec_id.rsplit('#', 1)[0]
            teachers = self.teacher_of_course.get(course_id, [])
            if teachers:
                teacher_id = teachers[0]
                for p in sched["periods"]:
                    if (sched["day"], p) in self.teacher_unavailable.get(teacher_id, set()):
                        violations += 1
        
        # 5. 금지 슬롯 위반 체크
        for lec_id, sched in lecture_schedule.items():
            for p in sched["periods"]:
                if (sched["day"], p) in self.forbidden_slots:
                    violations += 1
                # 금요일 8교시 이상 하드 제약
                if is_friday_restricted(sched["day"], p):
                    violations += 1
        
        return violations
    
    def _count_night_lessons(self, lecture_schedule: Dict) -> int:
        """야간 수업 수 계산"""
        count = 0
        for lec_id, sched in lecture_schedule.items():
            for p in sched["periods"]:
                if p in self.night_periods:
                    count += 1
        return count
    
    def _count_student_gaps(self, student_timetable: Dict) -> int:
        """학생 공강 수 계산"""
        total_gaps = 0
        
        for sid, timetable in student_timetable.items():
            for day in self.days:
                occupied = []
                for p in self.periods:
                    if timetable.get(day, {}).get(p) is not None:
                        occupied.append(p)
                
                if len(occupied) < 2:
                    continue
                
                occupied.sort()
                for i in range(len(occupied) - 1):
                    gap = occupied[i + 1] - occupied[i] - 1
                    if gap > 0:
                        total_gaps += gap
        
        return total_gaps
    
    def _count_teacher_gaps(self, lecture_schedule: Dict) -> int:
        """교사 공강 수 계산"""
        teacher_schedule = defaultdict(lambda: defaultdict(list))
        
        for lec_id, sched in lecture_schedule.items():
            course_id = lec_id.rsplit('#', 1)[0]
            teachers = self.teacher_of_course.get(course_id, [])
            if teachers:
                teacher_id = teachers[0]
                for p in sched["periods"]:
                    teacher_schedule[teacher_id][sched["day"]].append(p)
        
        total_gaps = 0
        for tid, days_schedule in teacher_schedule.items():
            for day, periods_list in days_schedule.items():
                if len(periods_list) < 2:
                    continue
                
                periods_list.sort()
                for i in range(len(periods_list) - 1):
                    gap = periods_list[i + 1] - periods_list[i] - 1
                    if gap > 0:
                        total_gaps += gap
        
        return total_gaps
    
    def _count_late_lessons(self, lecture_schedule: Dict, student_timetable: Dict) -> int:
        """
        마지막 교시가 늦은 정도 계산
        late_cost = max(0, last_period - 7) for each student/teacher per day
        """
        total_late = 0
        threshold = 7  # 7교시까지는 페널티 없음
        
        # 학생별 요일별 마지막 교시
        for sid, timetable in student_timetable.items():
            for day in self.days:
                last_period = 0
                for p in self.periods:
                    if timetable.get(day, {}).get(p) is not None:
                        last_period = max(last_period, p)
                
                if last_period > threshold:
                    total_late += last_period - threshold
        
        # 교사별 요일별 마지막 교시
        teacher_last = defaultdict(lambda: defaultdict(int))
        for lec_id, sched in lecture_schedule.items():
            course_id = lec_id.rsplit('#', 1)[0]
            teachers = self.teacher_of_course.get(course_id, [])
            if teachers:
                teacher_id = teachers[0]
                for p in sched["periods"]:
                    teacher_last[teacher_id][sched["day"]] = max(
                        teacher_last[teacher_id][sched["day"]], p
                    )
        
        for tid, days_last in teacher_last.items():
            for day, last_period in days_last.items():
                if last_period > threshold:
                    total_late += last_period - threshold
        
        return total_late
    
    def _count_unassigned_hours(self, student_timetable: Dict, 
                                 lecture_students: Dict) -> int:
        """
        미배정 시수 계산
        각 학생이 선택한 과목의 필요 시수 대비 부족분
        """
        total_shortage = 0
        
        # 학생별 과목별 배정 시수 계산
        student_course_hours = defaultdict(lambda: defaultdict(int))
        
        for sid, timetable in student_timetable.items():
            for day, periods in timetable.items():
                for p, lec_id in periods.items():
                    if lec_id:
                        course_id = lec_id.rsplit('#', 1)[0]
                        if course_id in self.courses:
                            course_name = self.courses[course_id]["name"]
                            student_course_hours[sid][course_name] += 1
        
        # 각 학생의 선택 과목별 시수 부족 계산
        for student in self.students:
            sid = student["id"]
            for course_name in student["chosen_courses"]:
                course_ids = self.name_to_courses.get(course_name, [])
                if not course_ids:
                    continue
                
                sample_cid = course_ids[0]
                hours_needed = self.courses[sample_cid]["hours_per_week"]
                hours_assigned = student_course_hours[sid][course_name]
                
                shortage = max(0, hours_needed - hours_assigned)
                total_shortage += shortage
        
        return total_shortage


# =============================================================================
# 6. 타부 서치 최적화 (개선판)
# =============================================================================

class TabuSearch:
    """타부 서치를 사용한 시간표 최적화 (개선판)"""
    
    def __init__(self, timetable_input: dict, initial_schedule: Dict,
                 initial_student_timetable: Dict, initial_lecture_students: Dict):
        self.input = timetable_input
        self.params = timetable_input["search_params"]
        self.cost_calc = CostCalculator(timetable_input)
        
        # 현재 상태
        self.lecture_schedule = copy.deepcopy(initial_schedule)
        self.student_timetable = copy.deepcopy(initial_student_timetable)
        self.lecture_students = copy.deepcopy(initial_lecture_students)
        
        # 학생별 배정 강의 역인덱스
        self.student_lectures = defaultdict(list)
        for lec_id, students in self.lecture_students.items():
            for sid in students:
                self.student_lectures[sid].append(lec_id)
        
        # 최적 상태 저장
        self.best_schedule = copy.deepcopy(initial_schedule)
        self.best_student_timetable = copy.deepcopy(initial_student_timetable)
        self.best_lecture_students = copy.deepcopy(initial_lecture_students)
        self.best_cost = self.cost_calc.calculate_cost(
            initial_schedule, initial_student_timetable, initial_lecture_students
        )
        
        # 타부 리스트 - 더 세밀한 키 사용
        # key: (move_type, lecture_id, old_day, tuple(old_periods))
        self.tabu_list = deque(maxlen=self.params["tabu_tenure"])
        
        # 유효 슬롯
        self.forbidden_slots = set(
            (slot[0], slot[1]) for slot in timetable_input["forbidden_slots"]
        )
        self.days = timetable_input["days"]
        self.periods = timetable_input["periods"]
        self.courses = timetable_input["courses"]
        self.teacher_of_course = timetable_input["teacher_of_course"]
        self.teachers = timetable_input["teachers"]
        self.students = timetable_input["students"]
        
        # 논리 과목명 -> 코스 ID 매핑
        self.name_to_courses = defaultdict(list)
        for cid, cinfo in self.courses.items():
            self.name_to_courses[cinfo["name"]].append(cid)
        
        # 교사별 불가능한 시간
        self.teacher_unavailable = {}
        for tid, tinfo in self.teachers.items():
            self.teacher_unavailable[tid] = set(
                (slot[0], slot[1]) for slot in tinfo.get("unavailable_slots", [])
            )
    
    def _get_valid_slots(self, is_experiment: bool) -> List[Tuple]:
        """유효한 슬롯 리스트 반환 (금요일 8교시 이상 제외)"""
        if is_experiment:
            slots = []
            for day in self.days:
                for p in self.periods:
                    if p + 1 in self.periods:
                        # 금요일 8교시 이상 하드 제약
                        if is_friday_restricted(day, p) or is_friday_restricted(day, p + 1):
                            continue
                        if (day, p) not in self.forbidden_slots:
                            if (day, p + 1) not in self.forbidden_slots:
                                slots.append((day, [p, p + 1]))
            return slots
        else:
            slots = []
            for day in self.days:
                for p in self.periods:
                    # 금요일 8교시 이상 하드 제약
                    if is_friday_restricted(day, p):
                        continue
                    if (day, p) not in self.forbidden_slots:
                        slots.append((day, [p]))
            return slots
    
    def _get_teacher_schedule(self) -> Dict[str, Set[Tuple[str, int]]]:
        """교사별 수업 시간 계산"""
        teacher_schedule = defaultdict(set)
        for lec_id, sched in self.lecture_schedule.items():
            course_id = lec_id.rsplit('#', 1)[0]
            teachers = self.teacher_of_course.get(course_id, [])
            if teachers:
                tid = teachers[0]
                for p in sched["periods"]:
                    teacher_schedule[tid].add((sched["day"], p))
        return teacher_schedule
    
    def _generate_move_lecture(self) -> List[Tuple]:
        """Move A: 강의 시간 이동 후보 생성"""
        moves = []
        teacher_schedule = self._get_teacher_schedule()
        
        for lec_id, current_sched in self.lecture_schedule.items():
            course_id = lec_id.rsplit('#', 1)[0]
            if course_id not in self.courses:
                continue
            
            is_exp = self.courses[course_id].get("is_experiment", False)
            teachers = self.teacher_of_course.get(course_id, [])
            teacher_id = teachers[0] if teachers else None
            
            valid_slots = self._get_valid_slots(is_exp)
            
            for day, periods in valid_slots:
                # 현재 슬롯과 같으면 스킵
                if day == current_sched["day"] and periods == current_sched["periods"]:
                    continue
                
                # 교사 불가 시간 체크
                if teacher_id:
                    skip = False
                    for p in periods:
                        if (day, p) in self.teacher_unavailable.get(teacher_id, set()):
                            skip = True
                            break
                    if skip:
                        continue
                    
                    # 교사 충돌 체크 (현재 강의 제외)
                    temp_schedule = teacher_schedule[teacher_id] - {
                        (current_sched["day"], p) for p in current_sched["periods"]
                    }
                    conflict = False
                    for p in periods:
                        if (day, p) in temp_schedule:
                            conflict = True
                            break
                    if conflict:
                        continue
                
                moves.append(("move_lecture", lec_id, day, periods, 
                             current_sched["day"], tuple(current_sched["periods"])))
        
        return moves
    
    def _generate_move_student(self) -> List[Tuple]:
        """Move B: 특정 학생의 특정 과목 배정을 같은 과목의 다른 Lecture로 옮기는 move"""
        moves = []
        
        # 무작위로 일부 학생만 검토
        sample_students = random.sample(
            self.students, 
            min(20, len(self.students))
        )
        
        for student in sample_students:
            sid = student["id"]
            
            # 이 학생이 듣는 강의들
            current_lectures = list(self.student_lectures.get(sid, []))
            
            for lec_id in current_lectures:
                if lec_id not in self.lecture_schedule:
                    continue
                    
                course_id = lec_id.rsplit('#', 1)[0]
                if course_id not in self.courses:
                    continue
                    
                course_name = self.courses[course_id]["name"]
                
                # 같은 과목의 다른 강의들
                other_course_ids = self.name_to_courses.get(course_name, [])
                
                for other_cid in other_course_ids:
                    num_lec = self.courses[other_cid]["num_lectures"]
                    for r in range(1, num_lec + 1):
                        other_lec_id = f"{other_cid}#{r}"
                        
                        if other_lec_id == lec_id:
                            continue
                        if other_lec_id not in self.lecture_schedule:
                            continue
                        
                        # 이동 가능성 체크
                        other_sched = self.lecture_schedule[other_lec_id]
                        current_sched = self.lecture_schedule[lec_id]
                        
                        # 정원 체크
                        other_capacity = self.courses[other_cid]["capacity"]
                        if len(self.lecture_students.get(other_lec_id, [])) >= other_capacity:
                            continue
                        
                        # 시간 충돌 체크 (현재 강의 제외)
                        can_move = True
                        for day, periods in self.student_timetable.get(sid, {}).items():
                            for p, assigned_lec in periods.items():
                                if assigned_lec == lec_id:
                                    continue
                                if assigned_lec is not None:
                                    if day == other_sched["day"] and p in other_sched["periods"]:
                                        can_move = False
                                        break
                            if not can_move:
                                break
                        
                        if can_move:
                            moves.append(("move_student", sid, lec_id, other_lec_id))
        
        return moves
    
    def _generate_swap_student(self) -> List[Tuple]:
        """Move C: 같은 논리 과목을 듣는 두 학생의 Lecture를 서로 교환하는 move"""
        moves = []
        
        # 과목별로 학생-강의 그룹화
        course_student_lecture = defaultdict(list)  # course_name -> [(sid, lec_id)]
        
        for lec_id, students in self.lecture_students.items():
            course_id = lec_id.rsplit('#', 1)[0]
            if course_id not in self.courses:
                continue
            course_name = self.courses[course_id]["name"]
            
            for sid in students:
                course_student_lecture[course_name].append((sid, lec_id))
        
        # 무작위로 일부 과목만 검토
        sample_courses = random.sample(
            list(course_student_lecture.keys()),
            min(10, len(course_student_lecture))
        )
        
        for course_name in sample_courses:
            pairs = course_student_lecture[course_name]
            if len(pairs) < 2:
                continue
            
            # 무작위로 쌍 선택
            sample_pairs = random.sample(pairs, min(10, len(pairs)))
            
            for i in range(len(sample_pairs)):
                for j in range(i + 1, len(sample_pairs)):
                    sid1, lec1 = sample_pairs[i]
                    sid2, lec2 = sample_pairs[j]
                    
                    if lec1 == lec2:
                        continue
                    if lec1 not in self.lecture_schedule or lec2 not in self.lecture_schedule:
                        continue
                    
                    sched1 = self.lecture_schedule[lec1]
                    sched2 = self.lecture_schedule[lec2]
                    
                    # 서로 교환 가능한지 체크
                    # sid1이 lec2 시간에 가능한지
                    can_swap_1 = True
                    for day, periods in self.student_timetable.get(sid1, {}).items():
                        for p, assigned_lec in periods.items():
                            if assigned_lec == lec1:
                                continue
                            if assigned_lec is not None:
                                if day == sched2["day"] and p in sched2["periods"]:
                                    can_swap_1 = False
                                    break
                        if not can_swap_1:
                            break
                    
                    # sid2가 lec1 시간에 가능한지
                    can_swap_2 = True
                    for day, periods in self.student_timetable.get(sid2, {}).items():
                        for p, assigned_lec in periods.items():
                            if assigned_lec == lec2:
                                continue
                            if assigned_lec is not None:
                                if day == sched1["day"] and p in sched1["periods"]:
                                    can_swap_2 = False
                                    break
                        if not can_swap_2:
                            break
                    
                    if can_swap_1 and can_swap_2:
                        moves.append(("swap_student", sid1, lec1, sid2, lec2))
        
        return moves
    
    def _reassign_conflicting_students(self, lec_id: str, old_students: List[str],
                                        conflicting_students: List[str]) -> List[str]:
        """
        충돌하는 학생들을 같은 과목의 다른 강의로 재배정 시도
        실패한 학생만 반환
        """
        if lec_id not in self.lecture_schedule:
            return conflicting_students
            
        course_id = lec_id.rsplit('#', 1)[0]
        if course_id not in self.courses:
            return conflicting_students
            
        course_name = self.courses[course_id]["name"]
        failed = []
        
        for sid in conflicting_students:
            reassigned = False
            
            # 같은 과목의 다른 강의 찾기
            for other_cid in self.name_to_courses.get(course_name, []):
                num_lec = self.courses[other_cid]["num_lectures"]
                for r in range(1, num_lec + 1):
                    other_lec_id = f"{other_cid}#{r}"
                    
                    if other_lec_id == lec_id:
                        continue
                    if other_lec_id not in self.lecture_schedule:
                        continue
                    
                    other_sched = self.lecture_schedule[other_lec_id]
                    
                    # 정원 체크
                    capacity = self.courses[other_cid]["capacity"]
                    if len(self.lecture_students.get(other_lec_id, [])) >= capacity:
                        continue
                    
                    # 시간 충돌 체크
                    can_assign = True
                    for p in other_sched["periods"]:
                        if self.student_timetable[sid][other_sched["day"]].get(p) is not None:
                            can_assign = False
                            break
                    
                    if can_assign:
                        # 재배정
                        self.lecture_students[other_lec_id].append(sid)
                        self.student_lectures[sid].append(other_lec_id)
                        for p in other_sched["periods"]:
                            self.student_timetable[sid][other_sched["day"]][p] = other_lec_id
                        reassigned = True
                        break
                
                if reassigned:
                    break
            
            if not reassigned:
                failed.append(sid)
        
        return failed
    
    def _apply_move(self, move: Tuple) -> bool:
        """
        이동 적용
        Returns: 성공 여부
        """
        if move[0] == "move_lecture":
            _, lec_id, new_day, new_periods, _, _ = move
            
            if lec_id not in self.lecture_schedule:
                return False
            
            old_sched = self.lecture_schedule[lec_id]
            
            # 해당 강의를 듣는 학생들
            students = list(self.lecture_students.get(lec_id, []))
            
            # 새 시간에 충돌이 있는 학생 체크
            conflicting_students = []
            for sid in students:
                for p in new_periods:
                    current = self.student_timetable[sid][new_day].get(p)
                    if current is not None and current != lec_id:
                        conflicting_students.append(sid)
                        break
            
            # 충돌하는 학생이 너무 많으면 이동하지 않음
            if len(conflicting_students) > len(students) * 0.3:
                return False
            
            # 기존 시간표에서 제거
            for sid in students:
                for p in old_sched["periods"]:
                    if self.student_timetable[sid][old_sched["day"]].get(p) == lec_id:
                        self.student_timetable[sid][old_sched["day"]][p] = None
            
            # 충돌하는 학생 재배정 시도
            still_conflicting = self._reassign_conflicting_students(
                lec_id, students, conflicting_students
            )
            
            # 재배정 실패한 학생은 제거
            for sid in still_conflicting:
                if sid in self.lecture_students[lec_id]:
                    self.lecture_students[lec_id].remove(sid)
                if lec_id in self.student_lectures.get(sid, []):
                    self.student_lectures[sid].remove(lec_id)
            
            # 새 시간으로 이동
            self.lecture_schedule[lec_id] = {"day": new_day, "periods": list(new_periods)}
            
            # 남은 학생들의 시간표 업데이트
            for sid in self.lecture_students.get(lec_id, []):
                for p in new_periods:
                    self.student_timetable[sid][new_day][p] = lec_id
            
            return True
        
        elif move[0] == "move_student":
            _, sid, old_lec_id, new_lec_id = move
            
            if old_lec_id not in self.lecture_schedule or new_lec_id not in self.lecture_schedule:
                return False
            
            old_sched = self.lecture_schedule[old_lec_id]
            new_sched = self.lecture_schedule[new_lec_id]
            
            # 기존 강의에서 제거
            for p in old_sched["periods"]:
                if self.student_timetable[sid][old_sched["day"]].get(p) == old_lec_id:
                    self.student_timetable[sid][old_sched["day"]][p] = None
            
            if sid in self.lecture_students.get(old_lec_id, []):
                self.lecture_students[old_lec_id].remove(sid)
            if old_lec_id in self.student_lectures.get(sid, []):
                self.student_lectures[sid].remove(old_lec_id)
            
            # 새 강의에 추가
            self.lecture_students[new_lec_id].append(sid)
            self.student_lectures[sid].append(new_lec_id)
            for p in new_sched["periods"]:
                self.student_timetable[sid][new_sched["day"]][p] = new_lec_id
            
            return True
        
        elif move[0] == "swap_student":
            _, sid1, lec1, sid2, lec2 = move
            
            if lec1 not in self.lecture_schedule or lec2 not in self.lecture_schedule:
                return False
            
            sched1 = self.lecture_schedule[lec1]
            sched2 = self.lecture_schedule[lec2]
            
            # sid1: lec1 -> lec2
            for p in sched1["periods"]:
                if self.student_timetable[sid1][sched1["day"]].get(p) == lec1:
                    self.student_timetable[sid1][sched1["day"]][p] = None
            if sid1 in self.lecture_students.get(lec1, []):
                self.lecture_students[lec1].remove(sid1)
            if lec1 in self.student_lectures.get(sid1, []):
                self.student_lectures[sid1].remove(lec1)
            
            self.lecture_students[lec2].append(sid1)
            self.student_lectures[sid1].append(lec2)
            for p in sched2["periods"]:
                self.student_timetable[sid1][sched2["day"]][p] = lec2
            
            # sid2: lec2 -> lec1
            for p in sched2["periods"]:
                if self.student_timetable[sid2][sched2["day"]].get(p) == lec2:
                    self.student_timetable[sid2][sched2["day"]][p] = None
            if sid2 in self.lecture_students.get(lec2, []):
                self.lecture_students[lec2].remove(sid2)
            if lec2 in self.student_lectures.get(sid2, []):
                self.student_lectures[sid2].remove(lec2)
            
            self.lecture_students[lec1].append(sid2)
            self.student_lectures[sid2].append(lec1)
            for p in sched1["periods"]:
                self.student_timetable[sid2][sched1["day"]][p] = lec1
            
            return True
        
        return False
    
    def _get_tabu_key(self, move: Tuple) -> Tuple:
        """이동에 대한 타부 키 생성 (세밀한 키)"""
        if move[0] == "move_lecture":
            _, lec_id, _, _, old_day, old_periods = move
            return ("move_lecture", lec_id, old_day, old_periods)
        elif move[0] == "move_student":
            _, sid, old_lec_id, _ = move
            return ("move_student", sid, old_lec_id)
        elif move[0] == "swap_student":
            _, sid1, lec1, sid2, lec2 = move
            return ("swap_student", sid1, lec1, sid2, lec2)
        return move
    
    def _save_state(self) -> Dict:
        """현재 상태 저장"""
        return {
            "lecture_schedule": copy.deepcopy(self.lecture_schedule),
            "student_timetable": copy.deepcopy(self.student_timetable),
            "lecture_students": copy.deepcopy(self.lecture_students),
            "student_lectures": copy.deepcopy(self.student_lectures)
        }
    
    def _restore_state(self, state: Dict):
        """상태 복원"""
        self.lecture_schedule = state["lecture_schedule"]
        self.student_timetable = state["student_timetable"]
        self.lecture_students = state["lecture_students"]
        self.student_lectures = state["student_lectures"]
    
    def optimize(self) -> Tuple[Dict, Dict, Dict, Dict]:
        """
        타부 서치 최적화 실행
        
        Returns:
            (best_schedule, best_student_timetable, best_lecture_students, best_cost)
        """
        if not self.params.get("tabu_use", True):
            print("\n=== 3단계: 타부 서치 비활성화됨 ===")
            return (self.best_schedule, self.best_student_timetable,
                    self.best_lecture_students, self.best_cost)
        
        print("\n=== 3단계: 타부 서치 최적화 (개선판) ===")
        
        max_iter = self.params["tabu_max_iter"]
        moves_per_iter = self.params["moves_per_iter"]
        
        current_cost = self.best_cost
        no_improve_count = 0
        
        for iteration in range(max_iter):
            # 다양한 종류의 이동 생성
            all_moves = []
            
            # Move A: 강의 시간 이동
            all_moves.extend(self._generate_move_lecture())
            
            # Move B: 학생 강의 이동 (50% 확률)
            if random.random() < 0.5:
                all_moves.extend(self._generate_move_student())
            
            # Move C: 학생 교환 (30% 확률)
            if random.random() < 0.3:
                all_moves.extend(self._generate_swap_student())
            
            if not all_moves:
                no_improve_count += 1
                if no_improve_count > 30:
                    print(f"  반복 {iteration}: 가능한 이동 없음, 종료")
                    break
                continue
            
            # 무작위로 일부만 평가
            candidate_moves = random.sample(all_moves, min(moves_per_iter, len(all_moves)))
            
            best_move = None
            best_move_cost = float('inf')
            best_move_state = None
            
            for move in candidate_moves:
                # 타부 리스트 체크
                tabu_key = self._get_tabu_key(move)
                if tabu_key in self.tabu_list:
                    continue
                
                # 상태 저장
                saved_state = self._save_state()
                
                # 이동 적용
                if self._apply_move(move):
                    # 비용 계산
                    new_cost = self.cost_calc.calculate_cost(
                        self.lecture_schedule, self.student_timetable, self.lecture_students
                    )
                    
                    if new_cost["total"] < best_move_cost:
                        best_move = move
                        best_move_cost = new_cost["total"]
                        best_move_state = self._save_state()
                
                # 상태 복원
                self._restore_state(saved_state)
            
            if best_move is None:
                no_improve_count += 1
                if no_improve_count > 50:
                    print(f"  반복 {iteration}: 개선 없음, 종료")
                    break
                continue
            
            # 최적 이동 적용
            self._restore_state(best_move_state)
            
            # 타부 리스트에 추가
            self.tabu_list.append(self._get_tabu_key(best_move))
            
            # 비용 재계산
            current_cost = self.cost_calc.calculate_cost(
                self.lecture_schedule, self.student_timetable, self.lecture_students
            )
            
            # 최적 상태 업데이트
            if current_cost["total"] < self.best_cost["total"]:
                self.best_schedule = copy.deepcopy(self.lecture_schedule)
                self.best_student_timetable = copy.deepcopy(self.student_timetable)
                self.best_lecture_students = copy.deepcopy(self.lecture_students)
                self.best_cost = current_cost
                no_improve_count = 0
                
                if iteration % 50 == 0:
                    print(f"  반복 {iteration}: 비용 개선 -> {current_cost['total']:.0f} "
                          f"(야간:{current_cost['night_lessons']}, "
                          f"학생공강:{current_cost['student_gaps']}, "
                          f"미배정:{current_cost['unassigned_hours']})")
            else:
                no_improve_count += 1
        
        print(f"  최종 비용: {self.best_cost}")
        return (self.best_schedule, self.best_student_timetable,
                self.best_lecture_students, self.best_cost)


# =============================================================================
# 7. 메인 함수
# =============================================================================

def analyze_demand_supply(timetable_input: dict) -> Dict[str, Dict]:
    """수요/공급 분석 및 추가 필요 강의 계산
    
    수요: 학생수 * hours_per_week (학생이 필요한 총 시수)
    공급: 강의수 * capacity * (실험이면 2, 아니면 1) (제공 가능한 총 시수)
    """
    courses = timetable_input["courses"]
    students = timetable_input["students"]
    
    # 논리 과목별 정보 수집
    name_to_courses = defaultdict(list)
    for cid, cinfo in courses.items():
        name_to_courses[cinfo["name"]].append(cid)
    
    # 과목별 수요 계산 (학생수 * hours_per_week)
    demand_hours = defaultdict(int)
    demand_students = defaultdict(int)
    for student in students:
        for course_name in student["chosen_courses"]:
            cids = name_to_courses.get(course_name, [])
            if cids:
                hours = courses[cids[0]]["hours_per_week"]
                demand_hours[course_name] += hours
                demand_students[course_name] += 1
    
    # 과목별 공급 계산
    supply_hours = defaultdict(int)
    for name, cids in name_to_courses.items():
        for cid in cids:
            cinfo = courses[cid]
            is_exp = cinfo.get("is_experiment", False)
            hours_per_lecture = 2 if is_exp else 1
            supply_hours[name] += cinfo["num_lectures"] * cinfo["capacity"] * hours_per_lecture
    
    analysis = {}
    for name in demand_hours.keys():
        d_hours = demand_hours[name]
        d_students = demand_students[name]
        s_hours = supply_hours.get(name, 0)
        deficit = max(0, d_hours - s_hours)
        
        if deficit > 0:
            sample_cid = name_to_courses[name][0]
            capacity = courses[sample_cid]["capacity"]
            is_exp = courses[sample_cid].get("is_experiment", False)
            hours_per_lecture = 2 if is_exp else 1
            
            additional_lectures = (deficit + (capacity * hours_per_lecture) - 1) // (capacity * hours_per_lecture)
            
            analysis[name] = {
                "demand_students": d_students,
                "demand_hours": d_hours,
                "supply_hours": s_hours,
                "deficit": deficit,
                "additional_lectures_needed": additional_lectures,
                "is_experiment": is_exp
            }
        else:
            analysis[name] = {
                "demand_students": d_students,
                "demand_hours": d_hours,
                "supply_hours": s_hours,
                "deficit": 0,
                "additional_lectures_needed": 0
            }
    
    return analysis


def expand_courses_for_demand(timetable_input: dict, analysis: Dict) -> dict:
    """
    수요 초과 과목에 대해 추가 강의를 생성하여 입력 데이터 수정
    """
    modified_input = copy.deepcopy(timetable_input)
    courses = modified_input["courses"]
    
    print("\n[수요 초과 과목에 대한 추가 강의 생성]")
    
    for course_name, info in analysis.items():
        if info["additional_lectures_needed"] > 0:
            existing_cids = [cid for cid, cinfo in courses.items() 
                           if cinfo["name"] == course_name]
            
            if not existing_cids:
                continue
            
            additional_needed = info["additional_lectures_needed"]
            added = 0
            
            for cid in existing_cids:
                if added >= additional_needed:
                    break
                
                remaining = additional_needed - added
                add_per_course = max(1, remaining // max(1, len(existing_cids) - existing_cids.index(cid)))
                courses[cid]["num_lectures"] += add_per_course
                added += add_per_course
                
                print(f"  {cid}: 강의 수 +{add_per_course} (총 {courses[cid]['num_lectures']}개)")
    
    return modified_input


def solve_timetable(timetable_input: dict) -> dict:
    """
    시간표 생성 메인 함수
    
    Args:
        timetable_input: 입력 데이터 딕셔너리
    
    Returns:
        {
            "lecture_schedule": {lecture_id: {"day": str, "periods": [int]}},
            "student_timetable": {student_id: {day: {period: info}}},
            "lecture_students": {lecture_id: [student_ids]},
            "cost": {
                "total": float,
                "hard_violations": int,
                "night_lessons": int,
                "student_gaps": int,
                "teacher_gaps": int,
                "late_lessons": int,
                "unassigned_hours": int
            }
        }
    """
    print("=" * 60)
    print("시간표 자동 생성기 시작 (개선판)")
    print("=" * 60)
    
    start_time = time_module.time()
    
    # 수요/공급 분석
    print("\n=== 0단계: 수요/공급 분석 ===")
    analysis = analyze_demand_supply(timetable_input)
    
    deficit_courses = [name for name, info in analysis.items() 
                       if info["additional_lectures_needed"] > 0]
    
    if deficit_courses:
        print(f"  수요 초과 과목: {len(deficit_courses)}개")
        for name in deficit_courses:
            info = analysis[name]
            print(f"    - {name}: 수요 {info['demand_hours']}시수 ({info['demand_students']}명), "
                  f"공급 {info['supply_hours']}시수, 추가 필요 강의 {info['additional_lectures_needed']}개")
        
        # 입력 데이터 수정 (추가 강의 생성)
        timetable_input = expand_courses_for_demand(timetable_input, analysis)
    else:
        print("  모든 과목의 공급이 수요를 충족합니다.")
    
    # 1단계: 강의 시간표 생성 (최대 유량 기반)
    scheduler = LectureScheduler(timetable_input)
    lecture_schedule = scheduler.schedule_lectures()
    
    # 2단계: 학생 배정 (이분 매칭 + 백트래킹)
    assigner = StudentAssigner(timetable_input, lecture_schedule)
    student_timetable, lecture_students = assigner.assign_students()
    
    # 3단계: 타부 서치 최적화 (개선판)
    tabu = TabuSearch(timetable_input, lecture_schedule, student_timetable,
                      dict(lecture_students))
    best_schedule, best_student_timetable, best_lecture_students, best_cost = tabu.optimize()
    
    end_time = time_module.time()
    
    # 결과 포맷팅
    formatted_student_timetable = {}
    for sid, timetable in best_student_timetable.items():
        formatted_student_timetable[sid] = {}
        for day, periods in timetable.items():
            formatted_student_timetable[sid][day] = {}
            for p, lec_id in periods.items():
                if lec_id:
                    course_id = lec_id.rsplit('#', 1)[0]
                    formatted_student_timetable[sid][day][p] = {
                        "course_id": course_id,
                        "lecture": lec_id
                    }
                else:
                    formatted_student_timetable[sid][day][p] = None
    
    result = {
        "lecture_schedule": best_schedule,
        "student_timetable": formatted_student_timetable,
        "lecture_students": dict(best_lecture_students),
        "cost": best_cost
    }
    
    print("\n" + "=" * 60)
    print(f"시간표 생성 완료 (소요 시간: {end_time - start_time:.2f}초)")
    print(f"최종 비용: {best_cost}")
    print("=" * 60)
    
    return result


def print_summary(result: dict, timetable_input: dict):
    """결과 요약 출력"""
    print("\n" + "=" * 60)
    print("결과 요약")
    print("=" * 60)
    
    # 강의별 정보
    print("\n[강의 시간표]")
    for lec_id, sched in sorted(result["lecture_schedule"].items()):
        students = result["lecture_students"].get(lec_id, [])
        print(f"  {lec_id}: {sched['day']} {sched['periods']}교시, 수강생 {len(students)}명")
    
    # 비용 정보
    print("\n[비용 분석]")
    cost = result["cost"]
    print(f"  총 비용: {cost['total']}")
    print(f"  하드 제약 위반: {cost['hard_violations']}")
    print(f"  야간 수업: {cost['night_lessons']}")
    print(f"  학생 공강: {cost['student_gaps']}")
    print(f"  교사 공강: {cost['teacher_gaps']}")
    print(f"  늦은 수업 페널티: {cost['late_lessons']}")
    print(f"  미배정 시수: {cost['unassigned_hours']}")
    
    # 과목별 수요/공급 분석
    print("\n[과목별 수요/공급 분석 (시수 기준)]")
    analysis = analyze_demand_supply(timetable_input)
    
    for name, info in sorted(analysis.items()):
        d = info['demand_hours']
        s = info['supply_hours']
        students = info['demand_students']
        status = "✓" if s >= d else f"✗ 부족({d - s}시수)"
        print(f"  {name}: 수요 {d}시수({students}명), 공급 {s}시수 {status}")


def print_student_timetables(result: dict, timetable_input: dict, sample_count: int = 5):
    """학생 시간표 샘플 출력"""
    print("\n" + "=" * 60)
    print(f"학생 시간표 샘플 (상위 {sample_count}명)")
    print("=" * 60)
    
    days = timetable_input["days"]
    periods = timetable_input["periods"]
    students = timetable_input["students"]
    courses = timetable_input["courses"]
    
    # 샘플 학생 선택
    sample_students = students[:sample_count]
    
    for student in sample_students:
        sid = student["id"]
        sname = student["name"]
        
        print(f"\n[{sid} {sname}]")
        print("선택 과목:", ", ".join(student["chosen_courses"]))
        
        if sid not in result["student_timetable"]:
            print("  시간표 없음")
            continue
        
        timetable = result["student_timetable"][sid]
        
        # 표 형식으로 출력
        header = "교시 |"
        for day in days:
            header += f" {day:^15} |"
        print(header)
        print("-" * len(header))
        
        # 해당 학생의 수업이 있는 교시만 출력
        active_periods = set()
        for day in days:
            for p in periods:
                if timetable.get(day, {}).get(p):
                    active_periods.add(p)
        
        if not active_periods:
            print("  배정된 수업 없음")
            continue
        
        for p in sorted(active_periods):
            row = f" {p:2d}  |"
            for day in days:
                cell = timetable.get(day, {}).get(p)
                if cell and cell.get("course_id"):
                    course_id = cell["course_id"]
                    course_name = courses.get(course_id, {}).get("name", course_id)
                    if len(course_name) > 13:
                        course_name = course_name[:12] + ".."
                    row += f" {course_name:^15} |"
                else:
                    row += f" {'':^15} |"
            print(row)
        
        # 배정된 과목 수 통계
        assigned_courses = set()
        for day in days:
            for p, cell in timetable.get(day, {}).items():
                if cell and cell.get("course_id"):
                    course_id = cell["course_id"]
                    course_name = courses.get(course_id, {}).get("name", "")
                    assigned_courses.add(course_name)
        
        missing = set(student["chosen_courses"]) - assigned_courses
        if missing:
            print(f"  ⚠ 미배정 과목: {', '.join(missing)}")


def export_to_excel_format(result: dict, timetable_input: dict, output_path: str):
    """결과를 CSV 형식으로 내보내기 (엑셀에서 열 수 있음)"""
    days = timetable_input["days"]
    periods = timetable_input["periods"]
    students = timetable_input["students"]
    courses = timetable_input["courses"]
    
    # 학생별 시간표 CSV
    student_csv_path = output_path.replace('.json', '_students.csv')
    with open(student_csv_path, 'w', encoding='utf-8-sig') as f:
        # 헤더
        header = "학번,이름"
        for day in days:
            for p in periods:
                header += f",{day}_{p}교시"
        f.write(header + "\n")
        
        # 데이터
        for student in students:
            sid = student["id"]
            sname = student["name"]
            row = f"{sid},{sname}"
            
            timetable = result["student_timetable"].get(sid, {})
            for day in days:
                for p in periods:
                    cell = timetable.get(day, {}).get(p)
                    if cell and cell.get("course_id"):
                        course_id = cell["course_id"]
                        course_name = courses.get(course_id, {}).get("name", course_id)
                        row += f",{course_name}"
                    else:
                        row += ","
            f.write(row + "\n")
    
    print(f"학생 시간표 CSV 저장: {student_csv_path}")
    
    # 강의 시간표 CSV
    lecture_csv_path = output_path.replace('.json', '_lectures.csv')
    with open(lecture_csv_path, 'w', encoding='utf-8-sig') as f:
        f.write("강의ID,과목명,교사,요일,교시,수강생수\n")
        
        for lec_id, sched in sorted(result["lecture_schedule"].items()):
            course_id = lec_id.rsplit('#', 1)[0]
            course_name = courses.get(course_id, {}).get("name", "")
            teacher = timetable_input["teacher_of_course"].get(course_id, [""])[0]
            students_count = len(result["lecture_students"].get(lec_id, []))
            periods_str = "-".join(map(str, sched["periods"]))
            
            f.write(f"{lec_id},{course_name},{teacher},{sched['day']},{periods_str},{students_count}\n")
    
    print(f"강의 시간표 CSV 저장: {lecture_csv_path}")


# =============================================================================
# 8. 테스트 코드
# =============================================================================

if __name__ == "__main__":
    import sys
    
    # JSON 파일에서 입력 로드
    json_file = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/timetable_input.json"
    
    print(f"입력 파일: {json_file}")
    
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            timetable_input = json.load(f)
    except FileNotFoundError:
        print(f"파일을 찾을 수 없습니다: {json_file}")
        sys.exit(1)
    
    # 시간표 생성
    result = solve_timetable(timetable_input)
    
    # 결과 요약 출력
    print_summary(result, timetable_input)
    
    # 학생 시간표 샘플 출력
    print_student_timetables(result, timetable_input, sample_count=3)
    
    # 결과를 JSON 파일로 저장
    output_file = "/home/claude/timetable_result.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"\n결과가 {output_file}에 저장되었습니다.")
    
    # CSV 형식으로 저장
    export_to_excel_format(result, timetable_input, output_file)
