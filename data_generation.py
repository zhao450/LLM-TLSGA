#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import random
from typing import List, Dict, Any


def generate_ffs_instance(
    num_jobs: int,
    num_stages: int,
    machines_per_stage: List[int],
    min_p: int = 1,
    max_p: int = 99,
    seed: int = None,
) -> Dict[str, Any]:
    """
    生成一个柔性流水车间调度实例（FFS）。

    processing_times[j][s][m] =
        作业 j 在阶段 s 上，如果选择该阶段的第 m 台机器时的加工时间
    """
    if len(machines_per_stage) != num_stages:
        raise ValueError(
            f"machines_per_stage 长度为 {len(machines_per_stage)}，"
            f"但 num_stages = {num_stages}"
        )

    rng = random.Random(seed)

    processing_times: List[List[List[int]]] = []

    for j in range(num_jobs):
        job_stages: List[List[int]] = []
        for s in range(num_stages):
            ms = machines_per_stage[s]
            stage_times: List[int] = []
            for m in range(ms):
                p = rng.randint(min_p, max_p)
                stage_times.append(p)
            job_stages.append(stage_times)
        processing_times.append(job_stages)

    instance = {
        "num_jobs": num_jobs,
        "num_stages": num_stages,
        "machines_per_stage": machines_per_stage,
        "min_p": min_p,
        "max_p": max_p,
        "processing_times": processing_times,
    }
    return instance


def write_instance_to_txt(instance: Dict[str, Any], filepath: str) -> None:
    """
    将实例写到 TXT 文件中。

    格式：
    第 1 行: J S
    第 2 行: M1 M2 ... MS
    后面 J * S 行:
        按作业 j、阶段 s 顺序，
        每行是该作业在该阶段所有机器上的加工时间。
    """
    J = instance["num_jobs"]
    S = instance["num_stages"]
    M = instance["machines_per_stage"]
    P = instance["processing_times"]

    with open(filepath, "w", encoding="utf-8") as f:
        # 第一行：J S
        f.write(f"{J} {S}\n")
        # 第二行：M1 M2 ... MS
        f.write(" ".join(str(x) for x in M) + "\n")
        # 后续 J * S 行
        for j in range(J):
            for s in range(S):
                times = P[j][s]
                f.write(" ".join(str(p) for p in times) + "\n")


def main(
    num_jobs: int,
    num_stages: int,
    machines_per_stage: List[int],
    min_p: int = 1,
    max_p: int = 99,
    seed: int = None,
    instance_id=None,
):
    """
    在 main() 的参数里直接确定生成参数。

    instance_id: 实例编号，用来在文件名后面加后缀区分不同实例。
    """
    # 生成实例
    instance = generate_ffs_instance(
        num_jobs=num_jobs,
        num_stages=num_stages,
        machines_per_stage=machines_per_stage,
        min_p=min_p,
        max_p=max_p,
        seed=seed,
    )

    # 确保 ./dataset 目录存在
    out_dir = "dataset"
    os.makedirs(out_dir, exist_ok=True)

    # 文件名：工件数J总机器数M_编号.txt，例如：J20M15_01.txt
    total_machines = sum(machines_per_stage)
    if instance_id is None:
        filepath = f"J{num_jobs}M{total_machines}.txt"
    else:
        filepath = f"J{num_jobs}M{total_machines}_{instance_id:02d}.txt"
    filepath = os.path.join(out_dir, filepath)

    # 写入文件
    write_instance_to_txt(instance, filepath)

    print("====== 柔性流水车间调度 TXT 实例生成 ======")
    print(f"实例编号: {instance_id}")
    print(f"作业数 (J): {num_jobs}")
    print(f"阶段数 (S): {num_stages}")
    print(f"每阶段机器数: {machines_per_stage}")
    print(f"总机器数 (M): {total_machines}")
    print(f"加工时间范围: [{min_p}, {max_p}]")
    print(f"随机种子: {seed}")
    print(f"输出文件: {filepath}")
    print("========================================")



if __name__ == "__main__":
    # ================== 小规模实例 ==================
    num_small_instances = 10

    small_num_jobs = 20          # 工件数 J
    small_num_stages = 3         # 阶段数 S
    small_machines_per_stage = [5] * small_num_stages  # 每阶段 5 台机器

    for k in range(1, num_small_instances + 1):
        main(
            num_jobs=small_num_jobs,
            num_stages=small_num_stages,
            machines_per_stage=small_machines_per_stage,
            min_p=1,
            max_p=50,
            seed=1000 + k,   # 小规模用一套 seed
            instance_id=k,   # 文件名后缀 _01 ~ _10
        )

    # ================== 大规模实例 ==================
    num_large_instances = 10

    large_num_jobs = 60          # 工件数 J
    large_num_stages = 5         # 阶段数 S
    large_machines_per_stage = [5] * large_num_stages  # 每阶段 5 台机器

    for k in range(1, num_large_instances + 1):
        main(
            num_jobs=large_num_jobs,
            num_stages=large_num_stages,
            machines_per_stage=large_machines_per_stage,
            min_p=1,
            max_p=50,
            seed=2000 + k,   # 大规模用另一套 seed
            instance_id=k,   # 同样 _01 ~ _10，但前缀不同，不会重名
        )


