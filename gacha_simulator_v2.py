"""
明日方舟：终末地 抽卡模拟器 v2.0
性能优化版本 - 使用numpy向量化 + 多进程并行
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, Counter
import time
import os
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# ==================== 配置常量 ====================

PLAYER_COUNT = 100_000
POOL_COUNT = 5
PULLS_PER_POOL = 100

# 角色池概率
BASE_SIX_STAR_RATE = 0.008
FIVE_STAR_RATE = 0.08
SOFT_PITY_START = 66
SOFT_PITY_INCREASE = 0.05
HARD_PITY = 80
SPARK_PITY = 120
UP_RATE = 0.5
REBATE_THRESHOLD = 60

# 武器池参数
WEAPON_SIX_STAR_RATE = 0.04
WEAPON_FIVE_STAR_RATE = 0.15
WEAPON_PITY = 40
WEAPON_UP_PITY = 80
WEAPON_PULL_COST = 1980
WEAPON_UP_RATE = 0.25           # 武器池UP率 25% 

# 配额
QUOTA_SIX_STAR = 2000
QUOTA_FIVE_STAR = 200
QUOTA_FOUR_STAR = 20

# 保留池
STANDARD_POOL_SIZE = 5
RETAINED_CHARS = {
    1: [], 2: [1], 3: [1, 2], 4: [2, 3], 5: [3, 4]
}

YUAN_PER_PULL = 18
BUDGET_OPTIONS = [80, 100, 120, 150]

# ==================== 高性能随机数生成器 ====================

def create_rng(seed=None):
    """创建独立的随机数生成器"""
    from numpy.random import SeedSequence, PCG64
    if seed is None:
        seed_seq = SeedSequence()
    else:
        seed_seq = SeedSequence(seed)
    return np.random.Generator(PCG64(seed_seq))


# ==================== 向量化核心函数 ====================

def get_six_star_rate_vectorized(pity: np.ndarray) -> np.ndarray:
    """向量化计算6★概率"""
    rates = np.full_like(pity, BASE_SIX_STAR_RATE, dtype=np.float64)

    # 软保底区间 (66-79)
    soft_mask = (pity >= SOFT_PITY_START) & (pity < HARD_PITY)
    rates[soft_mask] = BASE_SIX_STAR_RATE + (pity[soft_mask] - SOFT_PITY_START + 1) * SOFT_PITY_INCREASE

    # 硬保底
    hard_mask = pity >= HARD_PITY
    rates[hard_mask] = 1.0

    return np.clip(rates, 0, 1)


def simulate_single_pool_batch(
    n_players: int,
    pool_id: int,
    initial_pity: np.ndarray,
    available_pulls: np.ndarray,
    has_rebate: np.ndarray,
    initial_quota: np.ndarray,  # 累积配额（从上一池继承）
    pulls_per_pool: int,
    rng: np.random.Generator
) -> Dict:
    """
    批量模拟单个池子 - 向量化版本
    """
    # 初始化状态数组
    pity = initial_pity.copy()
    spark = np.zeros(n_players, dtype=np.int32)
    pulls_used = np.zeros(n_players, dtype=np.int32)
    quota = initial_quota.copy()  # 从累积配额开始
    quota_earned_this_pool = np.zeros(n_players, dtype=np.int32)  # 本池获得的配额

    # 结果数组
    got_current_up = np.zeros(n_players, dtype=bool)
    current_up_at_pull = np.full(n_players, -1, dtype=np.int32)
    up_method_spark = np.zeros(n_players, dtype=bool)

    six_star_count = np.zeros(n_players, dtype=np.int32)
    five_star_count = np.zeros(n_players, dtype=np.int32)
    four_star_count = np.zeros(n_players, dtype=np.int32)

    pity_normal = np.zeros(n_players, dtype=np.int32)
    pity_soft = np.zeros(n_players, dtype=np.int32)
    pity_hard = np.zeros(n_players, dtype=np.int32)

    retained_ups = [[] for _ in range(n_players)]

    # 返利加成
    available = available_pulls.copy()
    available[has_rebate] += 10

    retained_pool = RETAINED_CHARS.get(pool_id, [])
    total_pool_size = STANDARD_POOL_SIZE + len(retained_pool)

    # 逐抽模拟 (必须保证顺序依赖)
    max_pulls = int(np.max(available)) + 10

    for _ in range(max_pulls):
        # 找出还需要抽且还没出UP的玩家
        active = (~got_current_up) & (available > 0)
        if not np.any(active):
            break

        active_idx = np.where(active)[0]
        n_active = len(active_idx)

        # 更新计数
        spark[active_idx] += 1
        pulls_used[active_idx] += 1
        available[active_idx] -= 1

        # 检查井
        spark_trigger = spark[active_idx] >= SPARK_PITY
        if np.any(spark_trigger):
            spark_idx = active_idx[spark_trigger]
            got_current_up[spark_idx] = True
            current_up_at_pull[spark_idx] = pulls_used[spark_idx]
            up_method_spark[spark_idx] = True
            six_star_count[spark_idx] += 1
            quota[spark_idx] += QUOTA_SIX_STAR
            quota_earned_this_pool[spark_idx] += QUOTA_SIX_STAR
            pity[spark_idx] = 0
            spark[spark_idx] = 0

        # 非井玩家继续判定
        non_spark = active_idx[~spark_trigger]
        if len(non_spark) == 0:
            continue

        pity[non_spark] += 1

        # 计算概率并抽卡
        rates = get_six_star_rate_vectorized(pity[non_spark])
        rolls = rng.random(len(non_spark))

        # 出6★
        got_six = rolls < rates
        six_idx = non_spark[got_six]

        if len(six_idx) > 0:
            six_star_count[six_idx] += 1
            quota[six_idx] += QUOTA_SIX_STAR
            quota_earned_this_pool[six_idx] += QUOTA_SIX_STAR

            # 记录保底类型
            for idx in six_idx:
                if pity[idx] < SOFT_PITY_START:
                    pity_normal[idx] += 1
                elif pity[idx] < HARD_PITY:
                    pity_soft[idx] += 1
                else:
                    pity_hard[idx] += 1

            pity[six_idx] = 0

            # UP判定
            up_rolls = rng.random(len(six_idx))
            got_up = up_rolls < UP_RATE
            up_idx = six_idx[got_up]
            not_up_idx = six_idx[~got_up]

            # 出UP
            if len(up_idx) > 0:
                got_current_up[up_idx] = True
                current_up_at_pull[up_idx] = pulls_used[up_idx]

            # 歪了
            if len(not_up_idx) > 0 and len(retained_pool) > 0:
                retained_rolls = rng.random(len(not_up_idx))
                retained_prob = len(retained_pool) / total_pool_size
                hit_retained = retained_rolls < retained_prob

                for i, idx in enumerate(not_up_idx):
                    if hit_retained[i]:
                        hit_pool = rng.choice(retained_pool)
                        retained_ups[idx].append(hit_pool)

        # 出5★
        five_mask = (~got_six) & (rolls < rates + FIVE_STAR_RATE)
        five_idx = non_spark[five_mask]
        if len(five_idx) > 0:
            five_star_count[five_idx] += 1
            quota[five_idx] += QUOTA_FIVE_STAR
            quota_earned_this_pool[five_idx] += QUOTA_FIVE_STAR

        # 出4★
        four_mask = (~got_six) & (~five_mask)
        four_idx = non_spark[four_mask]
        if len(four_idx) > 0:
            four_star_count[four_idx] += 1
            quota[four_idx] += QUOTA_FOUR_STAR
            quota_earned_this_pool[four_idx] += QUOTA_FOUR_STAR

    # 60返利检查
    triggered_rebate = pulls_used >= REBATE_THRESHOLD

    # 武器池模拟
    weapon_pulls = np.zeros(n_players, dtype=np.int32)
    got_up_weapon = np.zeros(n_players, dtype=bool)
    weapon_pity_40 = np.zeros(n_players, dtype=np.int32)
    weapon_pity_80 = np.zeros(n_players, dtype=np.int32)
    weapon_quota_used = np.zeros(n_players, dtype=np.int32)  # 武器池消耗的配额

    # 只有出UP的玩家才抽武器
    weapon_eligible = got_current_up & (quota >= WEAPON_PULL_COST)
    weapon_idx = np.where(weapon_eligible)[0]

    for idx in weapon_idx:
        w_quota = quota[idx]
        w_quota_start = w_quota  # 记录开始时的配额
        w_pity = 0
        w_up_pity = 0
        w_pulls = 0

        while w_quota >= WEAPON_PULL_COST:
            w_quota -= WEAPON_PULL_COST

            for _ in range(10):
                w_pulls += 1
                w_pity += 1
                w_up_pity += 1

                # 80抽UP保底
                if w_up_pity >= WEAPON_UP_PITY:
                    got_up_weapon[idx] = True
                    weapon_pity_80[idx] = 1
                    break

                # 40抽6★保底
                if w_pity >= WEAPON_PITY:
                    w_pity = 0
                    weapon_pity_40[idx] = 1
                    if rng.random() < WEAPON_UP_RATE:
                        got_up_weapon[idx] = True
                        break
                    continue

                # 正常概率
                if rng.random() < WEAPON_SIX_STAR_RATE:
                    w_pity = 0
                    if rng.random() < WEAPON_UP_RATE:
                        got_up_weapon[idx] = True
                        break

            if got_up_weapon[idx]:
                break

        weapon_pulls[idx] = w_pulls
        weapon_quota_used[idx] = w_quota_start - w_quota  # 消耗的配额
        quota[idx] = w_quota  # 更新剩余配额（传递给下一池）

    return {
        'pity': pity,
        'pulls_used': pulls_used,
        'pulls_saved': available,
        'got_current_up': got_current_up,
        'current_up_at_pull': current_up_at_pull,
        'up_method_spark': up_method_spark,
        'six_star_count': six_star_count,
        'five_star_count': five_star_count,
        'four_star_count': four_star_count,
        'pity_normal': pity_normal,
        'pity_soft': pity_soft,
        'pity_hard': pity_hard,
        'retained_ups': retained_ups,
        'triggered_rebate': triggered_rebate,
        'quota': quota,  # 剩余配额（传递给下一池）
        'quota_earned_this_pool': quota_earned_this_pool,  # 本池获得的配额
        'weapon_quota_used': weapon_quota_used,  # 武器池消耗的配额
        'weapon_pulls': weapon_pulls,
        'got_up_weapon': got_up_weapon,
        'weapon_pity_40': weapon_pity_40,
        'weapon_pity_80': weapon_pity_80,
    }


# ==================== 0+1追求型策略函数 ====================

def get_six_star_rate(pity: int) -> float:
    """标量版本：计算6★概率"""
    if pity >= HARD_PITY:
        return 1.0
    elif pity >= SOFT_PITY_START:
        return BASE_SIX_STAR_RATE + (pity - SOFT_PITY_START + 1) * SOFT_PITY_INCREASE
    else:
        return BASE_SIX_STAR_RATE


def simulate_single_pool_chase_weapon(
    n_players: int,
    pool_id: int,
    initial_pity: np.ndarray,
    initial_quota: np.ndarray,
    pulls_per_pool: int,
    rng: np.random.Generator
) -> Dict:
    """
    0+1追求型策略的单池模拟

    流程：
    1. 抽角色池直到出UP
    2. 抽武器池
    3. 配额用完且武器没出 → 回抽角色到配额够一次 → 抽武器
    4. 循环直到出武器
    """
    # 结果数组
    total_pulls = np.zeros(n_players, dtype=np.int32)
    char_pulls = np.zeros(n_players, dtype=np.int32)  # 角色池抽数
    weapon_pulls = np.zeros(n_players, dtype=np.int32)  # 武器池抽数
    extra_pulls = np.zeros(n_players, dtype=np.int32)  # 氪金数
    loop_count = np.zeros(n_players, dtype=np.int32)  # 循环次数
    final_pity = np.zeros(n_players, dtype=np.int32)
    final_quota = np.zeros(n_players, dtype=np.int32)

    six_star_count = np.zeros(n_players, dtype=np.int32)
    five_star_count = np.zeros(n_players, dtype=np.int32)
    four_star_count = np.zeros(n_players, dtype=np.int32)

    spark_used = np.zeros(n_players, dtype=bool)  # 是否触发井
    weapon_pity_40_triggered = np.zeros(n_players, dtype=bool)
    weapon_pity_80_triggered = np.zeros(n_players, dtype=bool)

    retained_pool = RETAINED_CHARS.get(pool_id, [])
    total_pool_size = STANDARD_POOL_SIZE + len(retained_pool)

    retained_ups = [[] for _ in range(n_players)]

    for player_idx in range(n_players):
        pity = int(initial_pity[player_idx])
        quota = int(initial_quota[player_idx])
        pulls = 0
        c_pulls = 0  # 角色池抽数
        w_pulls = 0  # 武器池抽数
        loops = 0
        got_weapon = False

        six_count = 0
        five_count = 0
        four_count = 0

        spark_count = 0  # 井计数器
        used_spark = False

        # ========== 第一阶段：抽角色直到出UP ==========
        got_up = False
        while not got_up:
            pulls += 1
            c_pulls += 1
            pity += 1
            spark_count += 1

            # 检查井
            if spark_count >= SPARK_PITY:
                got_up = True
                used_spark = True
                six_count += 1
                quota += QUOTA_SIX_STAR
                pity = 0
                spark_count = 0
                break

            # 计算6★概率
            rate = get_six_star_rate(pity)
            roll = rng.random()

            if roll < rate:
                # 出6★
                six_count += 1
                quota += QUOTA_SIX_STAR
                pity = 0

                # UP判定
                if rng.random() < UP_RATE:
                    got_up = True
                else:
                    # 歪了，检查历史UP
                    if len(retained_pool) > 0:
                        if rng.random() < len(retained_pool) / total_pool_size:
                            hit_pool = rng.choice(retained_pool)
                            retained_ups[player_idx].append(hit_pool)
            elif roll < rate + FIVE_STAR_RATE:
                five_count += 1
                quota += QUOTA_FIVE_STAR
            else:
                four_count += 1
                quota += QUOTA_FOUR_STAR

        # ========== 第二阶段+循环：抽武器 ==========
        w_pity = 0  # 武器池6★保底
        w_up_pity = 0  # 武器池UP保底
        triggered_40 = False
        triggered_80 = False

        while not got_weapon:
            # 抽武器池直到配额用完或出武器
            while quota >= WEAPON_PULL_COST and not got_weapon:
                quota -= WEAPON_PULL_COST

                # 十连
                for _ in range(10):
                    w_pulls += 1
                    w_pity += 1
                    w_up_pity += 1

                    # 80抽UP保底
                    if w_up_pity >= WEAPON_UP_PITY:
                        got_weapon = True
                        triggered_80 = True
                        break

                    # 40抽6★保底
                    if w_pity >= WEAPON_PITY:
                        w_pity = 0
                        triggered_40 = True
                        if rng.random() < WEAPON_UP_RATE:
                            got_weapon = True
                            break
                        continue

                    # 正常概率出6★
                    if rng.random() < WEAPON_SIX_STAR_RATE:
                        w_pity = 0
                        if rng.random() < WEAPON_UP_RATE:
                            got_weapon = True
                            break

                if got_weapon:
                    break

            if got_weapon:
                break

            # 配额不够，回抽角色到配额≥1980
            loops += 1
            while quota < WEAPON_PULL_COST:
                pulls += 1
                c_pulls += 1
                pity += 1

                rate = get_six_star_rate(pity)
                roll = rng.random()

                if roll < rate:
                    six_count += 1
                    quota += QUOTA_SIX_STAR
                    pity = 0
                elif roll < rate + FIVE_STAR_RATE:
                    five_count += 1
                    quota += QUOTA_FIVE_STAR
                else:
                    four_count += 1
                    quota += QUOTA_FOUR_STAR

        # 记录结果
        total_pulls[player_idx] = pulls
        char_pulls[player_idx] = c_pulls
        weapon_pulls[player_idx] = w_pulls
        extra_pulls[player_idx] = max(0, pulls - pulls_per_pool)
        loop_count[player_idx] = loops
        final_pity[player_idx] = pity
        final_quota[player_idx] = quota

        six_star_count[player_idx] = six_count
        five_star_count[player_idx] = five_count
        four_star_count[player_idx] = four_count

        spark_used[player_idx] = used_spark
        weapon_pity_40_triggered[player_idx] = triggered_40
        weapon_pity_80_triggered[player_idx] = triggered_80

    return {
        'pity': final_pity,
        'pulls_used': total_pulls,
        'char_pulls': char_pulls,
        'weapon_pulls': weapon_pulls,
        'extra_pulls': extra_pulls,
        'loop_count': loop_count,
        'pulls_saved': np.zeros(n_players, dtype=np.int32),  # 追求型不剩抽
        'got_current_up': np.ones(n_players, dtype=bool),  # 追到为止
        'current_up_at_pull': char_pulls.copy(),
        'up_method_spark': spark_used,
        'six_star_count': six_star_count,
        'five_star_count': five_star_count,
        'four_star_count': four_star_count,
        'pity_normal': np.zeros(n_players, dtype=np.int32),  # 简化，不详细统计
        'pity_soft': np.zeros(n_players, dtype=np.int32),
        'pity_hard': np.zeros(n_players, dtype=np.int32),
        'retained_ups': retained_ups,
        'triggered_rebate': np.zeros(n_players, dtype=bool),  # 不适用
        'quota': final_quota,
        'quota_earned_this_pool': (six_star_count * QUOTA_SIX_STAR +
                                   five_star_count * QUOTA_FIVE_STAR +
                                   four_star_count * QUOTA_FOUR_STAR).astype(np.int32),
        'weapon_quota_used': np.zeros(n_players, dtype=np.int32),  # 追求型特殊处理
        'got_up_weapon': np.ones(n_players, dtype=bool),  # 追到为止
        'weapon_pity_40': weapon_pity_40_triggered.astype(np.int32),
        'weapon_pity_80': weapon_pity_80_triggered.astype(np.int32),
    }


def create_skip_result(n_players: int, pity: np.ndarray, available: np.ndarray, quota: np.ndarray) -> Dict:
    """为跳过的池子生成空结果"""
    return {
        'pity': pity.copy(),
        'pulls_used': np.zeros(n_players, dtype=np.int32),
        'pulls_saved': available.copy(),
        'got_current_up': np.zeros(n_players, dtype=bool),
        'current_up_at_pull': np.full(n_players, -1, dtype=np.int32),
        'up_method_spark': np.zeros(n_players, dtype=bool),
        'six_star_count': np.zeros(n_players, dtype=np.int32),
        'five_star_count': np.zeros(n_players, dtype=np.int32),
        'four_star_count': np.zeros(n_players, dtype=np.int32),
        'pity_normal': np.zeros(n_players, dtype=np.int32),
        'pity_soft': np.zeros(n_players, dtype=np.int32),
        'pity_hard': np.zeros(n_players, dtype=np.int32),
        'retained_ups': [[] for _ in range(n_players)],
        'triggered_rebate': np.zeros(n_players, dtype=bool),
        'quota': quota.copy(),
        'quota_earned_this_pool': np.zeros(n_players, dtype=np.int32),
        'weapon_quota_used': np.zeros(n_players, dtype=np.int32),
        'weapon_pulls': np.zeros(n_players, dtype=np.int32),
        'got_up_weapon': np.zeros(n_players, dtype=bool),
        'weapon_pity_40': np.zeros(n_players, dtype=np.int32),
        'weapon_pity_80': np.zeros(n_players, dtype=np.int32),
    }


def simulate_all_pools_batch(
    n_players: int,
    strategy: str,
    pulls_per_pool: int,
    rng: np.random.Generator
) -> Dict:
    """批量模拟所有池子"""

    # 初始状态
    pity = np.zeros(n_players, dtype=np.int32)
    remaining_pulls = np.zeros(n_players, dtype=np.int32)
    has_rebate = np.zeros(n_players, dtype=bool)
    accumulated_quota = np.zeros(n_players, dtype=np.int32)  # 累积配额

    all_pool_results = []

    for pool_id in range(1, POOL_COUNT + 1):
        if strategy == "conservative":
            # UP角色保守型策略
            if pool_id == 1:
                new_pulls = 120  # 第一池获得120抽
            else:
                new_pulls = pulls_per_pool  # 后续池子获得100抽

            available = remaining_pulls + new_pulls

            # 跳过逻辑：累积抽数 < 120 的玩家跳过
            skip_mask = available < SPARK_PITY  # 120

            if np.all(skip_mask):
                # 所有玩家都跳过，生成空结果
                result = create_skip_result(n_players, pity, available, accumulated_quota)
                # 跳过的玩家返利作废
                has_rebate = np.zeros(n_players, dtype=bool)
            elif np.any(skip_mask):
                # 部分玩家跳过，部分玩家抽
                # 先为所有玩家生成空结果
                result = create_skip_result(n_players, pity, available, accumulated_quota)

                # 对不跳过的玩家进行模拟
                active_idx = np.where(~skip_mask)[0]
                n_active = len(active_idx)

                # 提取不跳过玩家的状态
                active_pity = pity[active_idx].copy()
                active_available = available[active_idx].copy()
                active_rebate = has_rebate[active_idx].copy()
                active_quota = accumulated_quota[active_idx].copy()

                # 模拟不跳过的玩家
                active_result = simulate_single_pool_batch(
                    n_active, pool_id, active_pity, active_available, active_rebate,
                    active_quota, pulls_per_pool, rng
                )

                # 将结果合并回主结果
                for key in result:
                    if key == 'retained_ups':
                        for i, idx in enumerate(active_idx):
                            result['retained_ups'][idx] = active_result['retained_ups'][i]
                    elif isinstance(result[key], np.ndarray):
                        result[key][active_idx] = active_result[key]

                # 跳过的玩家返利作废
                has_rebate[skip_mask] = False
            else:
                # 所有玩家都不跳过，正常模拟
                result = simulate_single_pool_batch(
                    n_players, pool_id, pity, available, has_rebate, accumulated_quota, pulls_per_pool, rng
                )
        elif strategy == "chase_weapon":
            # 0+1追求型策略：每个池子都追到角色+武器
            result = simulate_single_pool_chase_weapon(
                n_players, pool_id, pity, accumulated_quota, pulls_per_pool, rng
            )
        else:
            # 其他策略保持原逻辑
            available = remaining_pulls + pulls_per_pool
            result = simulate_single_pool_batch(
                n_players, pool_id, pity, available, has_rebate, accumulated_quota, pulls_per_pool, rng
            )

        all_pool_results.append(result)

        # 更新状态
        pity = result['pity']
        remaining_pulls = result['pulls_saved']
        accumulated_quota = result['quota']  # 剩余配额传递给下一池

        # 返利传递（conservative策略的跳过处理已在上面完成）
        if strategy != "conservative":
            if pool_id < POOL_COUNT:
                has_rebate = result['triggered_rebate']
            else:
                has_rebate = np.zeros(n_players, dtype=bool)
        else:
            # conservative策略：正常抽卡的玩家传递返利
            if pool_id < POOL_COUNT:
                has_rebate = result['triggered_rebate']
            else:
                has_rebate = np.zeros(n_players, dtype=bool)

    return all_pool_results


def run_simulation_batch(strategy: str, pulls_per_pool: int = PULLS_PER_POOL, seed=None) -> Tuple[List[Dict], Dict]:
    """运行批量模拟"""
    rng = create_rng(seed)

    pool_results = simulate_all_pools_batch(PLAYER_COUNT, strategy, pulls_per_pool, rng)

    # 汇总统计
    summary = calculate_summary_from_batch(pool_results)

    return pool_results, summary


def calculate_summary_from_batch(pool_results: List[Dict]) -> Dict:
    """从批量结果计算汇总"""
    n = len(pool_results[0]['got_current_up'])

    # 收获统计
    count_0_plus_1 = np.zeros(n, dtype=np.int32)
    count_0_plus_0_current = np.zeros(n, dtype=np.int32)
    count_0_plus_0_retained = np.zeros(n, dtype=np.int32)
    total_pulls_used = np.zeros(n, dtype=np.int32)

    # 氪金统计（0+1追求型专用）
    total_extra_pulls = np.zeros(n, dtype=np.int32)
    total_char_pulls = np.zeros(n, dtype=np.int32)
    total_weapon_pulls = np.zeros(n, dtype=np.int32)
    total_loop_count = np.zeros(n, dtype=np.int32)

    # 收集每个玩家获得的所有UP角色（当期+历史，用于去重）
    all_up_chars = [set() for _ in range(n)]
    # 单独收集历史UP（用于单独统计）
    all_retained_ups = [set() for _ in range(n)]

    for pool_id, pr in enumerate(pool_results, start=1):
        got_up = pr['got_current_up']
        got_weapon = pr['got_up_weapon']

        count_0_plus_1 += (got_up & got_weapon).astype(np.int32)
        count_0_plus_0_current += (got_up & ~got_weapon).astype(np.int32)

        # 当期UP：获得了池pool_id的UP角色
        for i in np.where(got_up)[0]:
            all_up_chars[i].add(pool_id)

        # 历史UP：收集到集合中
        for i, retained in enumerate(pr['retained_ups']):
            all_retained_ups[i].update(retained)
            all_up_chars[i].update(retained)

        total_pulls_used += pr['pulls_used']

        # 氪金统计（仅chase_weapon策略有这些字段）
        if 'extra_pulls' in pr:
            total_extra_pulls += pr['extra_pulls']
        if 'char_pulls' in pr:
            total_char_pulls += pr['char_pulls']
        if 'weapon_pulls' in pr:
            total_weapon_pulls += pr['weapon_pulls']
        if 'loop_count' in pr:
            total_loop_count += pr['loop_count']

    # 统计每个玩家获得的不同UP角色数量
    unique_up_count = np.zeros(n, dtype=np.int32)
    for i in range(n):
        unique_up_count[i] = len(all_up_chars[i])
        count_0_plus_0_retained[i] = len(all_retained_ups[i])

    total_current_up = count_0_plus_1 + count_0_plus_0_current

    return {
        'total_players': n,
        'count_0_plus_1': count_0_plus_1,
        'count_0_plus_0_current': count_0_plus_0_current,
        'count_0_plus_0_retained': count_0_plus_0_retained,
        'total_current_up': total_current_up,
        'unique_up_count': unique_up_count,  # 新增：不同UP角色数（去重）
        'total_pulls_used': total_pulls_used,
        'all_5_up': np.sum(total_current_up == 5),
        'zero_up': np.sum(total_current_up == 0),
        'one_up': np.sum(total_current_up == 1),
        'zero_0_plus_1': np.sum(count_0_plus_1 == 0),
        # 氪金统计（0+1追求型专用）
        'total_extra_pulls': total_extra_pulls,
        'total_char_pulls': total_char_pulls,
        'total_weapon_pulls': total_weapon_pulls,
        'total_loop_count': total_loop_count,
    }


# ==================== Markdown 报告生成 ====================

class MarkdownReport:
    """Markdown报告生成器"""

    def __init__(self):
        self.lines = []
        self.base_level = 1  # 基础标题级别

    def set_base_level(self, level: int):
        """设置基础标题级别"""
        self.base_level = level

    def h1(self, text: str):
        self.lines.append(f"# {text}\n")

    def h2(self, text: str):
        self.lines.append(f"\n## {text}\n")

    def h3(self, text: str):
        self.lines.append(f"\n### {text}\n")

    def h4(self, text: str):
        self.lines.append(f"\n#### {text}\n")

    def h5(self, text: str):
        self.lines.append(f"\n##### {text}\n")

    def text(self, text: str):
        self.lines.append(f"{text}\n")

    def bullet(self, text: str, indent: int = 0):
        prefix = "  " * indent
        self.lines.append(f"{prefix}- {text}\n")

    def table(self, headers: List[str], rows: List[List[str]], align: List[str] = None):
        """生成Markdown表格"""
        if align is None:
            align = ['left'] * len(headers)

        # 表格前必须有空行才能正确渲染
        self.lines.append("\n")

        # 表头
        self.lines.append("| " + " | ".join(headers) + " |\n")

        # 分隔行
        sep = []
        for a in align:
            if a == 'center':
                sep.append(':---:')
            elif a == 'right':
                sep.append('---:')
            else:
                sep.append('---')
        self.lines.append("| " + " | ".join(sep) + " |\n")

        # 数据行
        for row in rows:
            self.lines.append("| " + " | ".join(str(x) for x in row) + " |\n")

    def hr(self):
        self.lines.append("\n---\n")

    def code_block(self, text: str, lang: str = ""):
        self.lines.append(f"\n```{lang}\n{text}\n```\n")

    def quote(self, text: str):
        self.lines.append(f"> {text}\n")

    def newline(self):
        self.lines.append("\n")

    def get_content(self) -> str:
        return "".join(self.lines)

    def save(self, filepath: str):
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(self.get_content())


def generate_pool_report(report: MarkdownReport, pool_results: List[Dict], pool_id: int):
    """生成单池报告"""
    pr = pool_results[pool_id - 1]
    n = len(pr['got_current_up'])

    report.h4(f"池 {pool_id}")

    # 角色池
    report.h5("角色池")

    got_up_count = np.sum(pr['got_current_up'])
    up_rate = got_up_count / n * 100

    report.text("**当期UP获取:**")
    report.bullet(f"获取率: **{up_rate:.2f}%**")

    if got_up_count > 0:
        normal_count = got_up_count - np.sum(pr['up_method_spark'])
        spark_count = np.sum(pr['up_method_spark'])
        report.bullet(f"直接出UP: {normal_count/got_up_count*100:.2f}% | 井获取: {spark_count/got_up_count*100:.2f}%")

        pulls_when_got = pr['current_up_at_pull'][pr['got_current_up']]
        avg_pulls = np.mean(pulls_when_got)
        p10, p25, p50, p75, p90 = np.percentile(pulls_when_got, [10, 25, 50, 75, 90])

        report.bullet(f"平均抽数(出UP玩家): **{avg_pulls:.1f}** 抽")
        report.bullet(f"分位数: P10={p10:.0f} P25={p25:.0f} P50={p50:.0f} P75={p75:.0f} P90={p90:.0f} 抽")

    avg_all = np.mean(pr['pulls_used'])
    report.bullet(f"平均抽数(所有玩家): {avg_all:.1f} 抽")

    report.text("\n**6★统计:**")
    avg_six = np.mean(pr['six_star_count'])
    report.bullet(f"平均出金数: {avg_six:.2f} 个")

    total_six = np.sum(pr['six_star_count'])
    if total_six > 0:
        normal_pct = np.sum(pr['pity_normal']) / total_six * 100
        soft_pct = np.sum(pr['pity_soft']) / total_six * 100
        hard_pct = np.sum(pr['pity_hard']) / total_six * 100
        report.bullet(f"保底分布: 正常={normal_pct:.1f}% 软保底={soft_pct:.1f}% 硬保底={hard_pct:.1f}%")

    # 历史UP歪出
    retained_counts = defaultdict(int)
    for retained_list in pr['retained_ups']:
        for from_pool in retained_list:
            retained_counts[from_pool] += 1

    if retained_counts:
        report.text("\n**历史UP歪出:**")
        for from_pool in sorted(retained_counts.keys()):
            rate = retained_counts[from_pool] / n * 100
            report.bullet(f"池{from_pool} UP歪出率: {rate:.2f}%")

    # 武器池
    weapon_participants = np.sum(pr['got_current_up'])
    if weapon_participants > 0:
        report.h5("武器池")
        report.quote("仅统计获得当期UP角色的玩家 | 武器池仅支持十连(1980配额/次)")

        # 配额统计
        # quota 现在是剩余配额，需要加上消耗才是可用配额
        remaining_quota = pr['quota']
        weapon_quota_used = pr['weapon_quota_used']
        quota_earned = pr['quota_earned_this_pool']

        # 本池可用配额 = 剩余配额 + 武器消耗
        available_quota = remaining_quota + weapon_quota_used
        # 上池继承配额 = 可用配额 - 本池获得
        inherited_quota = available_quota - quota_earned

        avg_quota_earned = np.mean(quota_earned)
        avg_inherited = np.mean(inherited_quota)
        avg_available = np.mean(available_quota)
        avg_weapon_used = np.mean(weapon_quota_used)
        avg_remaining = np.mean(remaining_quota)

        # 出UP玩家的配额
        quota_earned_participants = quota_earned[pr['got_current_up']]
        available_quota_participants = available_quota[pr['got_current_up']]
        avg_available_participants = np.mean(available_quota_participants)
        max_tens = avg_available_participants / WEAPON_PULL_COST

        # 配额来源分解验证
        avg_6star = np.mean(pr['six_star_count'])
        avg_5star = np.mean(pr['five_star_count'])
        avg_4star = np.mean(pr['four_star_count'])
        total_pulls_check = avg_6star + avg_5star + avg_4star

        quota_from_6 = avg_6star * QUOTA_SIX_STAR
        quota_from_5 = avg_5star * QUOTA_FIVE_STAR
        quota_from_4 = avg_4star * QUOTA_FOUR_STAR
        expected_quota = quota_from_6 + quota_from_5 + quota_from_4

        report.text("\n**配额统计:**")
        report.bullet(f"上池继承配额: {avg_inherited:.0f} 配额")
        report.bullet(f"本池获得配额: {avg_quota_earned:.0f} 配额")
        report.bullet(f"本池可用配额: **{avg_available:.0f}** 配额 (继承+获得)")
        report.bullet(f"武器池消耗: {avg_weapon_used:.0f} 配额")
        report.bullet(f"剩余配额(传下池): {avg_remaining:.0f} 配额")
        report.bullet(f"出UP玩家可用: {avg_available_participants:.0f} 配额 (约{max_tens:.1f}次十连)")

        report.text("\n**本池配额来源验证:**")
        report.bullet(f"本池平均抽数: {total_pulls_check:.1f} 抽 (6★:{avg_6star:.2f} + 5★:{avg_5star:.2f} + 4★:{avg_4star:.1f})")
        report.bullet(f"6★配额: {avg_6star:.2f}个 × 2000 = {quota_from_6:.0f}")
        report.bullet(f"5★配额: {avg_5star:.2f}个 × 200 = {quota_from_5:.0f}")
        report.bullet(f"4★配额: {avg_4star:.1f}个 × 20 = {quota_from_4:.0f}")
        report.bullet(f"合计: {expected_quota:.0f} 配额 (实际本池获得: {avg_quota_earned:.0f})")

        report.text("\n**抽取统计:**")
        report.bullet(f"参与玩家数: {weapon_participants:,} 人")

        # 所有参与玩家的武器池抽数统计
        all_weapon_pulls = pr['weapon_pulls'][pr['got_current_up']]
        actually_pulled = all_weapon_pulls > 0
        pulled_count = np.sum(actually_pulled)

        report.bullet(f"实际抽取玩家: {pulled_count:,} 人 ({pulled_count/weapon_participants*100:.1f}%)")

        if pulled_count > 0:
            # 所有抽了的玩家的平均抽数
            avg_all_weapon = np.mean(all_weapon_pulls[actually_pulled])
            avg_all_tens = avg_all_weapon / 10
            report.bullet(f"平均抽取(所有抽武器玩家): {avg_all_weapon:.1f} 抽 ({avg_all_tens:.1f} 次十连)")

        # 出了UP武器的玩家
        got_weapon_count = np.sum(pr['got_up_weapon'])
        weapon_rate = got_weapon_count / weapon_participants * 100
        report.bullet(f"UP武器获取率: **{weapon_rate:.2f}%** ({got_weapon_count:,} 人)")

        # 出UP武器玩家的平均抽数
        if got_weapon_count > 0:
            got_weapon_pulls = pr['weapon_pulls'][pr['got_up_weapon']]
            avg_got_weapon = np.mean(got_weapon_pulls)
            avg_got_tens = avg_got_weapon / 10
            report.bullet(f"平均抽取(出UP武器玩家): {avg_got_weapon:.1f} 抽 ({avg_got_tens:.1f} 次十连)")

        pity_40_rate = np.sum(pr['weapon_pity_40']) / weapon_participants * 100
        pity_80_rate = np.sum(pr['weapon_pity_80']) / weapon_participants * 100
        report.bullet(f"40保底触发: {pity_40_rate:.2f}% | 80保底触发: {pity_80_rate:.2f}%")


def generate_summary_report(report: MarkdownReport, summary: Dict, strategy_name: str):
    """生成汇总报告"""
    n = summary['total_players']

    report.h3(f"5池汇总")

    # 当期UP获取
    report.h4("当期UP获取")

    all_5_rate = summary['all_5_up'] / n * 100
    report.bullet(f"5池全获得: **{all_5_rate:.2f}%**")

    avg_up = np.mean(summary['total_current_up'])
    report.bullet(f"平均获得池数: {avg_up:.2f} 个")

    up_dist = Counter(summary['total_current_up'].tolist())
    dist_str = " | ".join([f"{i}池={up_dist.get(i,0)/n*100:.1f}%" for i in range(6)])
    report.bullet(f"获得数分布: {dist_str}")

    # 历史UP补偿
    report.h4("历史UP补偿价值")
    retained_players = np.sum(summary['count_0_plus_0_retained'] > 0)
    report.bullet(f"获得历史UP的玩家比例: {retained_players/n*100:.2f}%")
    report.bullet(f"平均每人歪出历史UP数: {np.mean(summary['count_0_plus_0_retained']):.2f} 个")

    # 玩家收获分布
    report.h4("玩家收获分布统计")

    # 1. 不同UP角色数量分布（当期+历史去重）
    report.text("\n**UP角色数量分布:**")
    report.quote("统计玩家获得的不同UP角色数量（池1UP~池5UP），无论是当期抽到还是从保留池歪出，同一角色只计1次")
    unique_up = summary['unique_up_count']
    dist_unique = Counter(unique_up.tolist())
    max_unique = int(np.max(unique_up))
    rows = [[f"{i}个", f"{dist_unique.get(i,0)/n*100:.2f}%"] for i in range(max_unique+1)]
    report.table(["UP角色数", "玩家占比"], rows, ['left', 'right'])

    # 2. 角色+武器分布表
    report.text("\n**角色+武器数量分布:**")
    report.quote("获得当期UP角色且配齐UP武器的数量")
    dist_01 = Counter(summary['count_0_plus_1'].tolist())
    rows = [[f"{i}个", f"{dist_01.get(i,0)/n*100:.2f}%"] for i in range(6)]
    report.table(["角色+武器数", "玩家占比"], rows, ['left', 'right'])

    # 3. 历史UP分布表
    report.text("\n**历史UP数量分布:**")
    report.quote("从保留池歪出的前期UP角色数量，同一角色多次歪出只计1次")
    dist_00r = Counter(summary['count_0_plus_0_retained'].tolist())
    max_retained = int(np.max(summary['count_0_plus_0_retained']))
    rows = [[f"{i}个", f"{dist_00r.get(i,0)/n*100:.2f}%"] for i in range(max_retained+1)]
    report.table(["历史UP数", "玩家占比"], rows, ['left', 'right'])

    # 综合评价
    report.h4("综合评价")
    avg_unique_up = np.mean(unique_up)
    avg_01 = np.mean(summary['count_0_plus_1'])
    avg_00r = np.mean(summary['count_0_plus_0_retained'])

    report.bullet(f"平均UP角色数: **{avg_unique_up:.2f}** 个 (去重后)")
    report.bullet(f"平均角色+武器数: **{avg_01:.2f}** 个")
    report.bullet(f"平均历史UP数: {avg_00r:.2f} 个")


def generate_resource_report(report: MarkdownReport, summary: Dict):
    """生成资源消耗报告"""
    n = summary['total_players']
    total_budget = PULLS_PER_POOL * POOL_COUNT

    report.h3("资源消耗分析")

    report.h4("抽数消耗统计")
    avg_used = np.mean(summary['total_pulls_used'])
    avg_saved = total_budget - avg_used

    report.bullet(f"5池总预算: {total_budget} 抽")
    report.bullet(f"平均实际消耗: **{avg_used:.1f}** 抽")
    report.bullet(f"平均剩余抽数: {avg_saved:.1f} 抽")
    report.bullet(f"抽数利用率: {avg_used/total_budget*100:.2f}%")

    report.text("\n**消耗分布:**")
    ranges = [(0, 100), (101, 200), (201, 300), (301, 400), (401, 500), (501, 9999)]
    rows = []
    for lo, hi in ranges:
        count = np.sum((summary['total_pulls_used'] >= lo) & (summary['total_pulls_used'] <= hi))
        label = f"{lo}-{hi}抽" if hi < 9999 else f"{lo}+抽"
        rows.append([label, f"{count/n*100:.2f}%"])
    report.table(["消耗区间", "玩家占比"], rows, ['left', 'right'])


def generate_pity_report(report: MarkdownReport, pool_results: List[Dict]):
    """生成保底机制报告"""
    report.h3("保底机制触发分析")

    total_normal = sum(np.sum(pr['pity_normal']) for pr in pool_results)
    total_soft = sum(np.sum(pr['pity_soft']) for pr in pool_results)
    total_hard = sum(np.sum(pr['pity_hard']) for pr in pool_results)
    total_spark = sum(np.sum(pr['up_method_spark']) for pr in pool_results)
    total_six = total_normal + total_soft + total_hard

    report.h4("角色池保底触发 (5池合计)")
    if total_six > 0:
        report.bullet(f"正常出金(1-65抽): {total_normal/total_six*100:.2f}% (共{total_normal:,}次)")
        report.bullet(f"软保底触发(66-79抽): {total_soft/total_six*100:.2f}% (共{total_soft:,}次)")
        report.bullet(f"硬保底触发(80抽): {total_hard/total_six*100:.2f}% (共{total_hard:,}次)")
    report.bullet(f"井触发(120抽): 共{total_spark:,}次")

    total_rebate = sum(np.sum(pr['triggered_rebate']) for pr in pool_results)
    report.h4("60返利机制")
    report.bullet(f"触发返利的池次: {total_rebate:,} 池次")

    total_weapon_40 = sum(np.sum(pr['weapon_pity_40']) for pr in pool_results)
    total_weapon_80 = sum(np.sum(pr['weapon_pity_80']) for pr in pool_results)
    total_weapon_participants = sum(np.sum(pr['got_current_up']) for pr in pool_results)

    report.h4("武器池保底触发")
    if total_weapon_participants > 0:
        report.bullet(f"40抽保底触发率: {total_weapon_40/total_weapon_participants*100:.2f}%")
        report.bullet(f"80抽UP保底触发率: {total_weapon_80/total_weapon_participants*100:.2f}%")


def generate_extreme_report(report: MarkdownReport, summary: Dict):
    """生成极端案例报告"""
    n = summary['total_players']

    report.h3("运气极端案例")

    report.h4("欧皇案例 (前1%玩家)")
    full_grad_mask = summary['count_0_plus_1'] == 5
    if np.any(full_grad_mask):
        min_pulls = np.min(summary['total_pulls_used'][full_grad_mask])
        report.bullet(f"最少抽数获得5个角色+武器: **{min_pulls}** 抽")

    report.h4("非酋案例 (后1%玩家)")
    zero_up_rate = summary['zero_up'] / n * 100
    report.bullet(f"5池0个当期UP角色的玩家: {zero_up_rate:.2f}% ({summary['zero_up']}人)")
    one_up_rate = summary['one_up'] / n * 100
    report.bullet(f"5池仅1个当期UP角色: {one_up_rate:.2f}%")

    report.h4("血亏统计")
    report.bullet(f"5池0个当期UP角色: {zero_up_rate:.2f}% ({summary['zero_up']}人)")
    report.bullet(f"5池仅1个当期UP角色: {one_up_rate:.2f}%")
    zero_01_rate = summary['zero_0_plus_1'] / n * 100
    report.bullet(f"5池0个角色+武器(都没配齐): {zero_01_rate:.2f}%")


def generate_economic_report(report: MarkdownReport, summary: Dict):
    """生成经济价值报告"""
    report.h3("经济价值换算")
    report.quote(f"假设 1抽 = {YUAN_PER_PULL}元")

    avg_pulls = np.mean(summary['total_pulls_used'])
    avg_01 = np.mean(summary['count_0_plus_1'])
    avg_current = np.mean(summary['total_current_up'])

    report.h4("单位成本")
    if avg_01 > 0:
        cost_per_01 = avg_pulls / avg_01
        report.bullet(f"平均每个角色+武器花费: {cost_per_01:.1f} 抽 = **{cost_per_01*YUAN_PER_PULL:.0f}** 元")
    if avg_current > 0:
        cost_per_up = avg_pulls / avg_current
        report.bullet(f"平均每个当期UP角色花费: {cost_per_up:.1f} 抽 = {cost_per_up*YUAN_PER_PULL:.0f} 元")
    report.bullet(f"5池平均总花费: {avg_pulls:.0f} 抽 = {avg_pulls*YUAN_PER_PULL:.0f} 元")


def generate_chase_weapon_report(report: MarkdownReport, pool_results: List[Dict], summary: Dict):
    """生成0+1追求型专属报告 - 氪金统计"""
    n = summary['total_players']
    total_budget = PULLS_PER_POOL * POOL_COUNT

    report.h3("氪金统计 (0+1追求型专属)")
    report.quote("氪金数 = 总消耗抽数 - 预算(100抽/池)")

    # 5池汇总
    report.h4("5池总计")
    avg_total = np.mean(summary['total_pulls_used'])
    avg_extra = np.mean(summary['total_extra_pulls'])
    avg_char = np.mean(summary['total_char_pulls'])
    avg_weapon = np.mean(summary['total_weapon_pulls'])
    avg_loop = np.mean(summary['total_loop_count'])

    report.bullet(f"5池预算: {total_budget} 抽")
    report.bullet(f"5池平均总消耗: **{avg_total:.1f}** 抽")
    report.bullet(f"5池平均氪金: **{avg_extra:.1f}** 抽 = **{avg_extra*YUAN_PER_PULL:.0f}** 元")
    report.bullet(f"角色池平均消耗: {avg_char:.1f} 抽")
    report.bullet(f"武器池平均消耗: {avg_weapon:.1f} 抽")
    report.bullet(f"平均回抽循环次数: {avg_loop:.2f} 次")

    # 氪金分布
    report.text("\n**氪金分布:**")
    extra_pulls = summary['total_extra_pulls']
    ranges = [(0, 0), (1, 50), (51, 100), (101, 200), (201, 300), (301, 9999)]
    rows = []
    for lo, hi in ranges:
        if lo == 0 and hi == 0:
            count = np.sum(extra_pulls == 0)
            label = "0抽(不氪)"
        elif hi == 9999:
            count = np.sum(extra_pulls > lo - 1)
            label = f"{lo}+抽"
        else:
            count = np.sum((extra_pulls >= lo) & (extra_pulls <= hi))
            label = f"{lo}-{hi}抽"
        rows.append([label, f"{count/n*100:.2f}%"])
    report.table(["氪金区间", "玩家占比"], rows, ['left', 'right'])

    # 各池详细
    report.h4("各池氪金详情")
    for pool_id, pr in enumerate(pool_results, start=1):
        if 'extra_pulls' not in pr:
            continue

        avg_pool_total = np.mean(pr['pulls_used'])
        avg_pool_extra = np.mean(pr['extra_pulls'])
        avg_pool_char = np.mean(pr['char_pulls'])
        avg_pool_weapon = np.mean(pr['weapon_pulls'])
        avg_pool_loop = np.mean(pr['loop_count'])

        zero_extra_rate = np.sum(pr['extra_pulls'] == 0) / n * 100

        report.text(f"\n**池 {pool_id}:**")
        report.bullet(f"预算: {PULLS_PER_POOL} 抽 | 平均消耗: {avg_pool_total:.1f} 抽 | 平均氪金: **{avg_pool_extra:.1f}** 抽")
        report.bullet(f"角色池: {avg_pool_char:.1f} 抽 | 武器池: {avg_pool_weapon:.1f} 抽 | 回抽循环: {avg_pool_loop:.2f} 次")
        report.bullet(f"不氪玩家: {zero_extra_rate:.1f}%")


def generate_comparison_table(report: MarkdownReport, results: Dict[str, Dict]):
    """生成策略对比表"""
    report.h2("策略对比总结")

    # 动态生成表头和策略列表
    strategy_keys = list(results.keys())
    strategy_names = {
        "single": "单抽",
        "ten": "十连",
        "smart": "智能",
        "conservative": "保守型",
        "chase_weapon": "0+1追求型"
    }
    headers = ["指标"] + [strategy_names.get(s, s) for s in strategy_keys]
    rows = []

    # 5池全当期UP率
    row = ["5池全当期UP率"]
    for s in strategy_keys:
        rate = results[s]['all_5_up'] / results[s]['total_players'] * 100
        row.append(f"{rate:.1f}%")
    rows.append(row)

    # 平均UP角色数（去重）
    row = ["平均UP角色数"]
    for s in strategy_keys:
        avg = np.mean(results[s]['unique_up_count'])
        row.append(f"{avg:.2f} 个")
    rows.append(row)

    # 平均角色+武器数
    row = ["平均角色+武器数"]
    for s in strategy_keys:
        avg = np.mean(results[s]['count_0_plus_1'])
        row.append(f"{avg:.2f} 个")
    rows.append(row)

    # 平均历史UP数
    row = ["平均历史UP数"]
    for s in strategy_keys:
        avg = np.mean(results[s]['count_0_plus_0_retained'])
        row.append(f"{avg:.2f} 个")
    rows.append(row)

    # 平均消耗抽数
    row = ["平均消耗抽数"]
    for s in strategy_keys:
        avg = np.mean(results[s]['total_pulls_used'])
        row.append(f"{avg:.0f} 抽")
    rows.append(row)

    # 5池全毕业率
    row = ["5池全毕业率"]
    for s in strategy_keys:
        full = np.sum(results[s]['count_0_plus_1'] == 5)
        rate = full / results[s]['total_players'] * 100
        row.append(f"{rate:.2f}%")
    rows.append(row)

    # 平均氪金数（仅chase_weapon策略有意义）
    row = ["平均氪金数"]
    for s in strategy_keys:
        if s == "chase_weapon":
            avg = np.mean(results[s]['total_extra_pulls'])
            row.append(f"**{avg:.0f}** 抽")
        else:
            row.append("-")
    rows.append(row)

    align = ['left'] + ['right'] * len(strategy_keys)
    report.table(headers, rows, align)


def run_sensitivity_analysis(report: MarkdownReport):
    """运行敏感性分析"""
    report.h2("敏感性分析")

    report.h3("不同预算对比 (使用智能策略)")

    headers = ["每池预算", "5池全UP率", "平均0+1数", "5池全毕业率"]
    rows = []

    for budget in BUDGET_OPTIONS:
        print(f"  敏感性分析: {budget}抽/池...")
        _, summary = run_simulation_batch("smart", budget)
        n = summary['total_players']

        all_5_rate = summary['all_5_up'] / n * 100
        avg_01 = np.mean(summary['count_0_plus_1'])
        full_grad = np.sum(summary['count_0_plus_1'] == 5) / n * 100

        rows.append([f"{budget} 抽/池", f"{all_5_rate:.2f}%", f"{avg_01:.2f} 个", f"{full_grad:.2f}%"])

    report.table(headers, rows, ['left', 'right', 'right', 'right'])


# ==================== 主函数 ====================

def main():
    """主函数"""
    print("=" * 60)
    print("明日方舟：终末地 抽卡模拟器 v2.0")
    print("=" * 60)

    report = MarkdownReport()

    # 标题
    report.h1("明日方舟：终末地 抽卡模拟分析报告")

    # 模拟参数
    report.h2("模拟参数")
    report.bullet(f"玩家数量: **{PLAYER_COUNT:,}**")
    report.bullet(f"卡池数量: {POOL_COUNT}")
    report.bullet(f"每池预算: {PULLS_PER_POOL} 抽")
    report.bullet(f"常驻池大小: {STANDARD_POOL_SIZE}")
    report.bullet(f"随机数生成器: numpy PCG64")

    results = {}
    all_pool_results = {}

    strategies = [
        ("single", "纯单抽"),
        ("ten", "纯十连"),
        ("smart", "智能策略"),
        ("conservative", "UP角色保守型"),
        ("chase_weapon", "0+1追求型"),
    ]

    # 运行三种策略
    for strategy_key, strategy_name in strategies:
        print(f"\n模拟策略: {strategy_name}...")
        start_time = time.time()

        pool_results, summary = run_simulation_batch(strategy_key)

        elapsed = time.time() - start_time
        print(f"  完成，耗时: {elapsed:.2f}秒")

        results[strategy_key] = summary
        all_pool_results[strategy_key] = pool_results

        report.hr()
        report.h2(f"策略: {strategy_name}")
        report.quote(f"样本: {PLAYER_COUNT:,} 玩家 | {POOL_COUNT} 卡池 | 每池 {PULLS_PER_POOL} 抽 | 耗时: {elapsed:.2f}秒")

        # 各池统计
        report.h3("各池详细统计")
        for pool_id in range(1, POOL_COUNT + 1):
            generate_pool_report(report, pool_results, pool_id)

        # 汇总报告
        generate_summary_report(report, summary, strategy_name)
        generate_resource_report(report, summary)
        generate_pity_report(report, pool_results)
        generate_extreme_report(report, summary)
        generate_economic_report(report, summary)

        # 0+1追求型专属报告
        if strategy_key == "chase_weapon":
            generate_chase_weapon_report(report, pool_results, summary)

    # 策略对比
    report.hr()
    generate_comparison_table(report, results)

    # 敏感性分析
    report.hr()
    print("\n运行敏感性分析...")
    run_sensitivity_analysis(report)

    # 完成
    report.hr()
    report.h2("模拟完成")
    report.text(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 保存文件
    output_dir = os.path.dirname(os.path.abspath(__file__))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"gacha_report_{timestamp}.md")

    report.save(output_file)

    print("\n" + "=" * 60)
    print(f"报告已保存到: {output_file}")
    print("=" * 60)

    return output_file


if __name__ == "__main__":
    main()
