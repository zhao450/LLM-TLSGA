import csv
import random
import json
import re
import os
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt

OPENAI_API_KEY = ""
OPENAI_BASE_URL = "https://api.siliconflow.cn/v1"
LLM_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
USE_LLM = False

HAS_LLM = False
client = None
try:
    from openai import OpenAI

    if USE_LLM and OPENAI_API_KEY:
        client = OpenAI(
            base_url=OPENAI_BASE_URL,
            api_key=OPENAI_API_KEY
        )
        HAS_LLM = True
except ImportError:
    client = None
    HAS_LLM = False


def _safe_parse_llm_json(content: str, cur: dict) -> dict:
    if not content:
        print("[LLM-Adapt] Empty LLM output, using current params.")
        return {
            "crossover_rate": cur["crossover_rate"],
            "mutation_rate": cur["mutation_rate"],
            "ls_max_iters": cur["ls_max_iters"],
        }

    text = content.strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            inner = parts[1].strip()
            if inner.lower().startswith("json"):
                inner = inner[4:].lstrip()
            try:
                obj = json.loads(inner)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                text = inner

    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        json_str = m.group(0)
        try:
            obj = json.loads(json_str)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    print("[LLM-Adapt] JSON decode failed, using current params.")
    return {
        "crossover_rate": cur["crossover_rate"],
        "mutation_rate": cur["mutation_rate"],
        "ls_max_iters": cur["ls_max_iters"],
    }


def compute_elite_ratio(
    fitness_values: List[float],
    elite_fraction: float = 0.1
) -> float:
    n = len(fitness_values)
    if n == 0:
        return 0.0

    best = min(fitness_values)
    worst = max(fitness_values)

    if worst == best:
        return 1.0

    elite_fraction = max(0.0, min(1.0, elite_fraction))
    threshold = best + elite_fraction * (worst - best)

    elite_count = sum(1 for f in fitness_values if f <= threshold)
    return elite_count / n


def compute_positional_variance(
    population_orders: List[List[int]],
    num_jobs: int
) -> float:
    n = len(population_orders)
    if n == 0 or num_jobs <= 1:
        return 0.0

    sum_pos = [0.0] * num_jobs
    sum_pos_sq = [0.0] * num_jobs
    valid_counts = [0] * num_jobs

    for order in population_orders:
        if len(order) != num_jobs:
            continue
        for pos, job in enumerate(order):
            if 0 <= job < num_jobs:
                sum_pos[job] += pos
                sum_pos_sq[job] += pos * pos
                valid_counts[job] += 1

    total_var = 0.0
    valid_jobs = 0
    for j in range(num_jobs):
        if valid_counts[j] == 0:
            continue
        mean_pos = sum_pos[j] / valid_counts[j]
        mean_pos_sq = sum_pos_sq[j] / valid_counts[j]
        var_j = max(0.0, mean_pos_sq - mean_pos * mean_pos)
        total_var += var_j
        valid_jobs += 1

    if valid_jobs == 0:
        return 0.0

    avg_var = total_var / valid_jobs

    max_var = (num_jobs ** 2 - 1) / 12.0 if num_jobs > 1 else 1.0
    if max_var <= 0.0:
        return 0.0

    norm_var = avg_var / max_var
    norm_var = max(0.0, min(1.0, norm_var))
    return norm_var


def call_llm_for_params(state: dict, model_name: str = LLM_MODEL_NAME) -> dict:
    cur = state["current_params"]

    if not HAS_LLM:
        return {
            "crossover_rate": cur["crossover_rate"],
            "mutation_rate": cur["mutation_rate"],
            "ls_max_iters": cur["ls_max_iters"],
        }

    state_json = json.dumps(state, ensure_ascii=False)

    prompt = f"""
You are an automatic hyperparameter controller for a genetic algorithm (GA)
that minimizes total tardiness in a flexible flow shop scheduling problem.

Your ONLY task is to slightly update three hyperparameters:
- crossover_rate  (controls exploitation via recombining good solutions)
- mutation_rate   (controls exploration via random changes)
- ls_max_iters    (controls local search intensity)

The current GA state is provided as JSON:
{state_json}

Field meanings:
- generation      : current generation index
- best_ttd        : best (lowest) total tardiness in the population
- avg_ttd         : average total tardiness in the population
- worst_ttd       : worst total tardiness in the population
- plateau         : number of consecutive generations WITHOUT global improvement
- diversity       : population diversity in [0, 1] (0 = almost identical, 1 = very diverse)
- population_size : number of individuals
- features        : {{
    "elite_ratio": in [0, 1], fraction of individuals whose fitness lies
                    very close to the best (many near-optimal solutions
                    means the population has converged around good regions),
    "positional_variance": in [0, 1], structural diversity of permutations
                    (0 = jobs appear in almost fixed positions,
                     1 = job positions vary a lot across individuals)
  }}
- current_params  : {{
    "crossover_rate": current crossover probability,
    "mutation_rate" : current mutation probability,
    "ls_max_iters"  : current local search iterations
  }}

Decision logic (do NOT output these words; they only guide you):

1) Determine the search mode (MORE_EXPLORATION, MORE_EXPLOITATION, or BALANCED):

   - If (diversity < 0.3 OR positional_variance < 0.3) AND plateau >= 10
       AND elite_ratio >= 0.5:
       -> population is structurally converged around a narrow basin of good solutions
          but progress has stalled.
          => NEEDS MORE_EXPLORATION.

   - Else if (diversity > 0.7 OR positional_variance > 0.7) AND plateau >= 5
       AND elite_ratio < 0.4:
       -> population is highly diverse and progress is slow, with few near-optimal
          solutions.
          => NEEDS MORE_EXPLOITATION.

   - Otherwise:
       -> BALANCED mode: minor, stable adjustments only.

2) Parameter adjustment rules:

   If MORE_EXPLORATION is needed:
   - slightly INCREASE mutation_rate by about +0.02 to +0.05 relative to
     current_params["mutation_rate"].
   - keep crossover_rate in a moderate-to-high range; you may slightly DECREASE it
     if it is very high, to reduce over-exploitation.
   - you may slightly INCREASE ls_max_iters, but keep it within a reasonable range.

   If MORE_EXPLOITATION is needed:
   - keep crossover_rate HIGH (e.g. in [0.85, 0.95]) and you may increase it slightly.
   - slightly DECREASE mutation_rate by about -0.02 to -0.05 relative to
     current_params["mutation_rate"].
   - you may slightly INCREASE ls_max_iters to intensify local search.

   If BALANCED:
   - keep crossover_rate and mutation_rate close to their current values,
     with only very small changes (absolute change <= 0.02).
   - keep ls_max_iters close to the current value as well.

General constraints:
- You MUST propose NEW parameters that are CLOSE to current_params
  (no large jumps).
- Respect the following hard bounds:
  crossover_rate in [0.5, 0.99]
  mutation_rate  in [0.01, 0.50]
  ls_max_iters   in [50, 300]

Output format (IMPORTANT):
- Return ONE and ONLY ONE valid JSON object.
- NO explanations, NO comments, NO extra text.

The JSON MUST have exactly these keys:
{{
  "crossover_rate": float,
  "mutation_rate": float,
  "ls_max_iters":  int
}}
"""

    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        content = (resp.choices[0].message.content or "").strip()

        params = _safe_parse_llm_json(content, cur)
        return params
    except Exception as e:
        print(f"[LLM-Adapt] LLM API call failed ({e}), using current params.")
        return {
            "crossover_rate": cur["crossover_rate"],
            "mutation_rate": cur["mutation_rate"],
            "ls_max_iters": cur["ls_max_iters"],
        }


def read_ffs_instance_txt(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    J, S = map(int, lines[0].split())
    machines_per_stage = list(map(int, lines[1].split()))

    processing_times: List[List[List[int]]] = [
        [[0] * machines_per_stage[s] for s in range(S)] for _ in range(J)
    ]

    idx = 2
    for j in range(J):
        for s in range(S):
            times = list(map(int, lines[idx].split()))
            idx += 1
            processing_times[j][s] = times

    return J, S, machines_per_stage, processing_times


def decode_schedule(
    order: List[int],
    J: int,
    S: int,
    machines_per_stage: List[int],
    processing_times: List[List[List[int]]],
) -> List[List[int]]:
    completion = [[0] * S for _ in range(J)]
    machine_ready = [[0] * machines_per_stage[s] for s in range(S)]

    for s in range(S):
        for j in order:
            ready_job = completion[j][s - 1] if s > 0 else 0
            best_m = None
            best_finish = None
            for m in range(machines_per_stage[s]):
                start_time = max(ready_job, machine_ready[s][m])
                finish_time = start_time + processing_times[j][s][m]
                if best_finish is None or finish_time < best_finish:
                    best_finish = finish_time
                    best_m = m
            completion[j][s] = best_finish
            machine_ready[s][best_m] = best_finish

    return completion


def calc_ttd(
    completion: List[List[int]],
    due_dates: List[int],
) -> int:
    J = len(completion)
    S = len(completion[0])
    total_tardiness = 0
    for j in range(J):
        Cj = completion[j][S - 1]
        Tj = max(0, Cj - due_dates[j])
        total_tardiness += Tj
    return total_tardiness


def ox_crossover(parent1: List[int], parent2: List[int], rng: random.Random) -> List[int]:
    n = len(parent1)
    a, b = sorted(rng.sample(range(n), 2))
    child: List[int] = [None] * n
    child[a: b + 1] = parent1[a: b + 1]
    p2_idx = 0
    for i in range(n):
        if child[i] is None:
            while parent2[p2_idx] in child:
                p2_idx += 1
            child[i] = parent2[p2_idx]
            p2_idx += 1
    return child


def mutate_swap(perm: List[int], rng: random.Random):
    i, j = rng.sample(range(len(perm)), 2)
    perm[i], perm[j] = perm[j], perm[i]


class FlexibleFlowShopGA:
    def __init__(
        self,
        J: int,
        S: int,
        machines_per_stage: List[int],
        processing_times: List[List[List[int]]],
        due_dates: List[int] = None,
        pop_size: int = 50,
        generations: int = 300,
        crossover_rate: float = 0.9,
        mutation_rate: float = 0.25,
        tournament_size: int = 3,
        seed: int = None,
        use_ls: bool = True,
        ls_trigger_patience: int = 25,
        ls_max_iters: int = 150,
        immigrants_ratio: float = 0.1,
        adapt_start_gen: int = 80,
    ):
        self.J = J
        self.S = S
        self.M = machines_per_stage
        self.P = processing_times

        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size

        self.rng = random.Random(seed)

        self.use_ls = use_ls
        self.ls_trigger_patience = ls_trigger_patience
        self.ls_max_iters = ls_max_iters
        self.immigrants_ratio = immigrants_ratio

        self.adapt_start_gen = adapt_start_gen

        self.llm_param_history: List[Dict[str, float]] = []

        if due_dates is None:
            self.due_dates = self._generate_due_dates()
        else:
            if len(due_dates) != J:
                raise ValueError("Length of due_dates must equal J.")
            self.due_dates = due_dates

    def _generate_due_dates(self) -> List[int]:
        due_dates: List[int] = []
        for j in range(self.J):
            min_proc = 0
            for s in range(self.S):
                min_proc += min(self.P[j][s])
            d_j = int(round(min_proc * 1.5))
            due_dates.append(d_j)
        return due_dates

    def _evaluate(self, order: List[int]) -> int:
        completion = decode_schedule(order, self.J, self.S, self.M, self.P)
        return calc_ttd(completion, self.due_dates)

    def _compute_job_tardiness(self, order: List[int]) -> List[int]:
        completion = decode_schedule(order, self.J, self.S, self.M, self.P)
        tardiness = [0] * self.J
        last_stage = self.S - 1
        for j in range(self.J):
            Cj = completion[j][last_stage]
            tardiness[j] = max(0, Cj - self.due_dates[j])
        return tardiness

    def _init_population(self):
        base = list(range(self.J))
        population = []
        for _ in range(self.pop_size):
            ind = base[:]
            self.rng.shuffle(ind)
            fitness = self._evaluate(ind)
            population.append({"order": ind, "fitness": fitness})
        return population

    def _tournament_select(self, population):
        cand = self.rng.sample(population, self.tournament_size)
        return min(cand, key=lambda x: x["fitness"])

    def _estimate_diversity(self, population) -> float:
        seen = set()
        for ind in population:
            seen.add(tuple(ind["order"]))
        return len(seen) / len(population)

    def _adapt_parameters_with_llm(
        self,
        generation: int,
        best_fitness: int,
        avg_fitness: float,
        worst_fitness: int,
        plateau_counter: int,
        diversity: float,
        elite_ratio: float,
        positional_variance: float,
    ):
        if not USE_LLM:
            return

        model_label = LLM_MODEL_NAME if HAS_LLM else "no_llm"

        state = {
            "generation": generation,
            "best_ttd": best_fitness,
            "avg_ttd": avg_fitness,
            "worst_ttd": worst_fitness,
            "plateau": plateau_counter,
            "population_size": self.pop_size,
            "diversity": diversity,
            "features": {
                "elite_ratio": elite_ratio,
                "positional_variance": positional_variance,
            },
            "current_params": {
                "crossover_rate": self.crossover_rate,
                "mutation_rate": self.mutation_rate,
                "ls_max_iters": self.ls_max_iters,
            },
            "llm_model": model_label,
        }

        raw_params = call_llm_for_params(state, model_name=LLM_MODEL_NAME)
        if not raw_params:
            return

        old_cr = self.crossover_rate
        old_mr = self.mutation_rate
        old_ls = self.ls_max_iters

        target_cr = old_cr
        target_mr = old_mr
        target_ls = old_ls

        if "crossover_rate" in raw_params:
            try:
                target_cr = float(raw_params["crossover_rate"])
            except (TypeError, ValueError):
                pass

        if "mutation_rate" in raw_params:
            try:
                target_mr = float(raw_params["mutation_rate"])
            except (TypeError, ValueError):
                pass

        if "ls_max_iters" in raw_params:
            try:
                target_ls = int(raw_params["ls_max_iters"])
            except (TypeError, ValueError):
                pass

        cr_min, cr_max = 0.8, 0.95

        if generation < 100:
            mr_min, mr_max = 0.20, 0.35
        elif generation < 200:
            mr_min, mr_max = 0.15, 0.35
        else:
            mr_min, mr_max = 0.10, 0.40

        ls_min, ls_max = 100, 250

        target_cr = max(cr_min, min(cr_max, target_cr))
        target_mr = max(mr_min, min(mr_max, target_mr))
        target_ls = max(ls_min, min(ls_max, target_ls))

        alpha = 0.3
        new_cr = (1 - alpha) * old_cr + alpha * target_cr
        new_mr = (1 - alpha) * old_mr + alpha * target_mr
        new_ls = int(round((1 - alpha) * old_ls + alpha * target_ls))

        new_cr = max(0.5, min(0.99, new_cr))
        new_mr = max(0.01, min(0.5, new_mr))
        new_ls = max(50, min(300, new_ls))

        self.crossover_rate = new_cr
        self.mutation_rate = new_mr
        self.ls_max_iters = new_ls

        print(
            f"[LLM-Adapt:{model_label}] Gen {generation}: "
            f"crossover {old_cr:.3f} -> {new_cr:.3f}, "
            f"mutation {old_mr:.3f} -> {new_mr:.3f}, "
            f"ls_max_iters {old_ls} -> {new_ls}"
        )

        self.llm_param_history.append(
            {
                "generation": generation,
                "best_ttd": best_fitness,
                "avg_ttd": avg_fitness,
                "worst_ttd": worst_fitness,
                "plateau": plateau_counter,
                "diversity": diversity,
                "elite_ratio": elite_ratio,
                "positional_variance": positional_variance,
                "model": model_label,
                "old_crossover": old_cr,
                "old_mutation": old_mr,
                "old_ls_max_iters": old_ls,
                "new_crossover": new_cr,
                "new_mutation": new_mr,
                "new_ls_max_iters": new_ls,
            }
        )

    def _local_search(self, order: List[int]) -> Tuple[List[int], int]:
        best_order = order[:]
        best_f = self._evaluate(best_order)

        for _ in range(self.ls_max_iters):
            if self.rng.random() < 0.5:
                neighbor = best_order[:]
                if self.rng.random() < 0.5:
                    i, j = self.rng.sample(range(self.J), 2)
                    neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
                    f = self._evaluate(neighbor)
                else:
                    i, j = self.rng.sample(range(self.J), 2)
                    if i > j:
                        i, j = j, i
                    job = neighbor.pop(j)
                    neighbor.insert(i, job)
                    f = self._evaluate(neighbor)
            else:
                tardiness = self._compute_job_tardiness(best_order)
                candidates = [j for j in range(self.J) if tardiness[j] > 0]
                if not candidates:
                    neighbor = best_order[:]
                    i, j = self.rng.sample(range(self.J), 2)
                    neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
                    f = self._evaluate(neighbor)
                else:
                    total_T = sum(tardiness[j] for j in candidates)
                    r = self.rng.uniform(0.0, total_T)
                    acc = 0.0
                    selected_job = candidates[0]
                    for j in candidates:
                        acc += tardiness[j]
                        if r <= acc:
                            selected_job = j
                            break
                    idx = best_order.index(selected_job)
                    base_seq = best_order[:idx] + best_order[idx + 1:]
                    max_positions = 10
                    n_pos = len(base_seq) + 1
                    if n_pos <= max_positions:
                        positions = list(range(n_pos))
                    else:
                        positions = sorted(self.rng.sample(range(n_pos), max_positions))
                    best_local_seq = None
                    best_local_fit = None
                    for pos in positions:
                        cand_seq = base_seq[:pos] + [selected_job] + base_seq[pos:]
                        fit = self._evaluate(cand_seq)
                        if best_local_fit is None or fit < best_local_fit:
                            best_local_fit = fit
                            best_local_seq = cand_seq
                    neighbor = best_local_seq
                    f = best_local_fit

            if f < best_f:
                best_f = f
                best_order = neighbor

        return best_order, best_f

    def _inject_random_immigrants(self, population: List[dict], keep_best: dict):
        num_immigrants = max(1, int(self.pop_size * self.immigrants_ratio))
        sorted_idx = sorted(
            range(len(population)),
            key=lambda i: population[i]["fitness"],
            reverse=True
        )
        base = list(range(self.J))
        replaced = 0
        for idx in sorted_idx:
            if population[idx]["order"] == keep_best["order"]:
                continue
            ind = base[:]
            self.rng.shuffle(ind)
            fitness = self._evaluate(ind)
            population[idx] = {"order": ind, "fitness": fitness}
            replaced += 1
            if replaced >= num_immigrants:
                break

    def run(self) -> Tuple[dict, List[int]]:
        population = self._init_population()
        best = min(population, key=lambda x: x["fitness"])
        best = {"order": best["order"][:], "fitness": best["fitness"]}

        ttd_history: List[int] = []
        plateau_counter = 0

        for gen in range(1, self.generations + 1):
            new_pop = []
            new_pop.append({"order": best["order"][:], "fitness": best["fitness"]})

            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(population)
                p2 = self._tournament_select(population)
                o1 = p1["order"][:]
                o2 = p2["order"][:]
                if self.rng.random() < self.crossover_rate:
                    c1 = ox_crossover(o1, o2, self.rng)
                    c2 = ox_crossover(o2, o1, self.rng)
                else:
                    c1, c2 = o1[:], o2[:]
                if self.rng.random() < self.mutation_rate:
                    mutate_swap(c1, self.rng)
                if self.rng.random() < self.mutation_rate:
                    mutate_swap(c2, self.rng)
                f1 = self._evaluate(c1)
                new_pop.append({"order": c1, "fitness": f1})
                if len(new_pop) < self.pop_size:
                    f2 = self._evaluate(c2)
                    new_pop.append({"order": c2, "fitness": f2})

            population = new_pop
            gen_best = min(population, key=lambda x: x["fitness"])

            if self.use_ls and plateau_counter >= self.ls_trigger_patience:
                ls_order, ls_fit = self._local_search(gen_best["order"])
                if ls_fit < gen_best["fitness"]:
                    gen_best = {"order": ls_order[:], "fitness": ls_fit}
                    worst_idx = max(
                        range(len(population)),
                        key=lambda i: population[i]["fitness"]
                    )
                    population[worst_idx] = {"order": ls_order[:], "fitness": ls_fit}
                    self._inject_random_immigrants(population, gen_best)

            if gen_best["fitness"] < best["fitness"]:
                best = {"order": gen_best["order"][:], "fitness": gen_best["fitness"]}
                plateau_counter = 0
            else:
                plateau_counter += 1

            fitness_values = [ind["fitness"] for ind in population]
            avg_f = sum(fitness_values) / len(fitness_values)
            worst_f = max(fitness_values)
            diversity = self._estimate_diversity(population)

            elite_ratio = compute_elite_ratio(fitness_values, elite_fraction=0.1)
            population_orders = [ind["order"] for ind in population]
            positional_variance = compute_positional_variance(population_orders, self.J)

            if gen >= self.adapt_start_gen and (
                gen % 20 == 0 or
                (plateau_counter >= self.ls_trigger_patience and gen % 5 == 0)
            ):
                self._adapt_parameters_with_llm(
                    generation=gen,
                    best_fitness=best["fitness"],
                    avg_fitness=avg_f,
                    worst_fitness=worst_f,
                    plateau_counter=plateau_counter,
                    diversity=diversity,
                    elite_ratio=elite_ratio,
                    positional_variance=positional_variance,
                )

            ttd_history.append(best["fitness"])

            if gen == 1 or gen % 20 == 0 or gen == self.generations:
                print(
                    f"Generation {gen:4d} | "
                    f"Best TTD = {best['fitness']} | "
                    f"Plateau = {plateau_counter}"
                )

        return best, ttd_history


def main(instance_path: str, seed: int = 42):
    J, S, M, P = read_ffs_instance_txt(instance_path)
    print("Instance loaded:")
    print("  Jobs (J)          =", J)
    print("  Stages (S)        =", S)
    print("  Machines per stage:", M)
    print(
        "  Using LLM:        =",
        USE_LLM and HAS_LLM,
        "| Model:",
        LLM_MODEL_NAME if (USE_LLM and HAS_LLM) else "N/A"
    )
    print(f"  Seed:             = {seed}")

    if J <= 30:
        category = "small"
    else:
        category = "large"

    instance_name = os.path.splitext(os.path.basename(instance_path))[0]

    base_result_dir = os.path.join("result", category)
    instance_result_dir = os.path.join(base_result_dir, instance_name)
    os.makedirs(instance_result_dir, exist_ok=True)

    ga = FlexibleFlowShopGA(
        J,
        S,
        M,
        P,
        due_dates=None,
        pop_size=1000,
        generations=200,
        crossover_rate=0.9,
        mutation_rate=0.25,
        tournament_size=3,
        seed=seed,
        use_ls=True,
        ls_trigger_patience=25,
        ls_max_iters=150,
        immigrants_ratio=0.15,
        adapt_start_gen=80,
    )

    print("Due dates (generated):")
    print(ga.due_dates)

    best, ttd_history = ga.run()
    best_order = best["order"]
    best_ttd = best["fitness"]
    completion = decode_schedule(best_order, J, S, M, P)

    print("\n========== Best solution (TTD objective, GA + LS + LLM) ==========")
    print("Instance:                      ", instance_name)
    print("Seed:                          ", seed)
    print("Best job order (0-based index):", best_order)
    print("Best total tardiness (TTD):    ", best_ttd)
    print("Job completion times (per stage):")
    for j in range(J):
        print(f"  Job {j}: {completion[j]}")
    print("=================================================================\n")

    csv_path = os.path.join(
        instance_result_dir,
        f"{instance_name}_seed{seed}_ttd_history.csv"
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Generation", "Best_TTD"])
        for gen_idx, ttd in enumerate(ttd_history, start=1):
            writer.writerow([gen_idx, ttd])
    print(f"TTD history saved to: {csv_path}")

    if USE_LLM and ga.llm_param_history:
        params_csv = os.path.join(
            instance_result_dir,
            f"{instance_name}_seed{seed}_llm_params_history.csv"
        )
        with open(params_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Generation",
                "Best_TTD",
                "Avg_TTD",
                "Worst_TTD",
                "Plateau",
                "Diversity",
                "Elite_Ratio",
                "Positional_Variance",
                "Model",
                "Old_Crossover",
                "Old_Mutation",
                "Old_LS_MaxIters",
                "New_Crossover",
                "New_Mutation",
                "New_LS_MaxIters",
            ])
            for rec in ga.llm_param_history:
                writer.writerow([
                    rec["generation"],
                    rec["best_ttd"],
                    rec["avg_ttd"],
                    rec["worst_ttd"],
                    rec["plateau"],
                    rec["diversity"],
                    rec["elite_ratio"],
                    rec["positional_variance"],
                    rec["model"],
                    rec["old_crossover"],
                    rec["old_mutation"],
                    rec["old_ls_max_iters"],
                    rec["new_crossover"],
                    rec["new_mutation"],
                    rec["new_ls_max_iters"],
                ])
        print(f"LLM parameter history saved to: {params_csv}")

    generations = list(range(1, len(ttd_history) + 1))
    plt.figure()
    plt.plot(generations, ttd_history, marker="o")
    plt.xlabel("Generation")
    plt.ylabel("Best TTD")
    plt.title(
        f"GA + LS + LLM Adaptation Convergence\n"
        f"Instance: {instance_name}, Seed: {seed}"
    )
    plt.grid(True)
    plt.tight_layout()
    fig_path = os.path.join(
        instance_result_dir,
        f"{instance_name}_seed{seed}_ttd_convergence.png"
    )
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Convergence figure saved to: {fig_path}")


if __name__ == "__main__":
    dataset_dir = "dataset"
    instance_paths: List[str] = []

    for name in sorted(os.listdir(dataset_dir)):
        if name.lower().endswith(".txt"):
            instance_paths.append(os.path.join(dataset_dir, name))

    for instance_path in instance_paths:
        try:
            J_val, _, _, _ = read_ffs_instance_txt(instance_path)
        except Exception as e:
            print(f"Skip {instance_path}: failed to read instance ({e})")
            continue

        if J_val > 30:
            print(f"Skip large instance {instance_path} (J = {J_val})")
            continue

        print(f"\n========== Start small instance {instance_path} (J = {J_val}) ==========")
        for seed in range(20):
            print(
                f"\n================ Running {instance_path} with seed={seed} ================"
            )
            main(instance_path, seed=seed)
