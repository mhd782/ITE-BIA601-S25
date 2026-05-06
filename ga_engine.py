"""
Genetic Algorithm engine for human-centric recommendations.

This module implements a GA whose individuals are fixed-size lists of
product IDs (recommendation sets). Fitness combines explicit ratings and
implicit behaviour signals following the research-driven design (see
Nature Portfolio, 2026). Mutation includes a 'discovery' operator that
encourages category diversity to reduce filter-bubble effects.
"""
from typing import List, Dict, Tuple, Optional
import random
import numpy as np


class GAEngine:
    def __init__(
        self,
        products_df,
        ratings_df,
        behavior_df,
        population_size: int = 50,
        rec_size: int = 5,
        behavior_weights: Optional[Dict[str, float]] = None,
        mutation_rate: float = 0.15,
        discovery_rate: float = 0.12,
        tournament_size: int = 3,
    ):
        self.products_df = products_df.copy()
        self.ratings_df = ratings_df.copy()
        self.behavior_df = behavior_df.copy()
        self.population_size = population_size
        self.rec_size = rec_size
        self.mutation_rate = mutation_rate
        self.discovery_rate = discovery_rate
        self.tournament_size = tournament_size

        # default behavioral weights: Purchase=1.0, Click=0.5, View=0.2
        self.behavior_weights = behavior_weights or {
            'purchase': 1.0,
            'click': 0.5,
            'view': 0.2,
        }

        # Product id list
        if 'product_id' in self.products_df.columns:
            self.product_ids = self.products_df['product_id'].dropna().unique().tolist()
        else:
            self.product_ids = []

        # Map product_id -> category (for discovery diversity)
        if 'product_id' in self.products_df.columns and 'category' in self.products_df.columns:
            self.cat_map = dict(zip(self.products_df['product_id'], self.products_df['category']))
        else:
            self.cat_map = {}

    def initialize_population(self) -> List[List]:
        pop = []
        pool = self.product_ids
        for _ in range(self.population_size):
            if len(pool) >= self.rec_size:
                ind = random.sample(pool, self.rec_size)
            else:
                # allow repeats if not enough products
                ind = [random.choice(pool) for _ in range(self.rec_size)] if pool else []
            pop.append(ind)
        return pop

    def _score_ratings(self, user_id, individual: List) -> float:
        # Sum explicit ratings for (user, product)
        if self.ratings_df.empty:
            return 0.0
        s = 0.0
        user_r = self.ratings_df
        for pid in individual:
            mask = (user_r.get('user_id') == user_id) if 'user_id' in user_r.columns else False
            if mask is False:
                # fallback if no proper columns
                continue
            rows = user_r[mask & (user_r.get('product_id') == pid)]
            if not rows.empty and 'rating' in rows.columns:
                s += float(rows['rating'].sum())
        return s

    def _score_behavior(self, user_id, individual: List) -> float:
        # Use counts from behavior_df and weights
        if self.behavior_df.empty:
            return 0.0
        s = 0.0
        b = self.behavior_df
        for pid in individual:
            # attempt columns: purchases, clicks, views
            row = b[(b.get('user_id') == user_id) & (b.get('product_id') == pid)]
            if row.empty:
                continue
            # take sums if multiple rows
            purchases = row.get('purchases')
            clicks = row.get('clicks')
            views = row.get('views')
            p = float(purchases.sum()) if purchases is not None else 0.0
            c = float(clicks.sum()) if clicks is not None else 0.0
            v = float(views.sum()) if views is not None else 0.0
            s += p * self.behavior_weights.get('purchase', 1.0)
            s += c * self.behavior_weights.get('click', 0.5)
            s += v * self.behavior_weights.get('view', 0.2)
        return s

    def _discovery_bonus(self, individual: List) -> float:
        # Encourage category diversity: compute proportion of most-common category
        if not individual or not self.cat_map:
            return 0.0
        cats = [self.cat_map.get(pid, None) for pid in individual]
        cats = [c for c in cats if c is not None]
        if not cats:
            return 0.0
        vals, counts = np.unique(cats, return_counts=True)
        max_prop = counts.max() / len(cats)
        # bonus is larger when max_prop is smaller (more diverse)
        return (1.0 - max_prop) * 5.0

    def fitness(self, individual: List, user_id) -> float:
        # Weighted combination: ratings + behavior + discovery
        score_r = self._score_ratings(user_id, individual)
        score_b = self._score_behavior(user_id, individual)
        bonus = self._discovery_bonus(individual)
        # weights chosen to reflect research emphasis on both history and implicit signals
        return float(score_r) + 0.8 * float(score_b) + float(bonus)

    def tournament_selection(self, population: List[List], fitnesses: List[float]) -> List:
        # Tournament selection: pick `tournament_size` random and return best
        idxs = random.sample(range(len(population)), min(self.tournament_size, len(population)))
        best = max(idxs, key=lambda i: fitnesses[i])
        return population[best][:]

    def single_point_crossover(self, parent_a: List, parent_b: List) -> Tuple[List, List]:
        if not parent_a or not parent_b:
            return parent_a[:], parent_b[:]
        n = len(parent_a)
        if n < 2:
            return parent_a[:], parent_b[:]
        point = random.randint(1, n - 1)
        child1 = parent_a[:point] + [p for p in parent_b if p not in parent_a[:point]]
        child2 = parent_b[:point] + [p for p in parent_a if p not in parent_b[:point]]
        # ensure exact length
        child1 = (child1 + parent_a)[:n]
        child2 = (child2 + parent_b)[:n]
        return child1, child2

    def mutate(self, individual: List):
        # Simple mutation: swap two positions or replace one product.
        if not individual or not self.product_ids:
            return
        if random.random() < self.mutation_rate:
            i, j = random.sample(range(len(individual)), 2)
            individual[i], individual[j] = individual[j], individual[i]

        # Discovery mutation: replace one item with a product of a different category
        if random.random() < self.discovery_rate and self.cat_map:
            # pick index to replace
            idx = random.randrange(len(individual))
            current_cats = [self.cat_map.get(pid) for pid in individual]
            most_common = None
            if current_cats:
                vals, counts = np.unique([c for c in current_cats if c is not None], return_counts=True)
                if len(vals):
                    most_common = vals[np.argmax(counts)]
            # find candidates in different category
            candidates = [pid for pid, cat in self.cat_map.items() if cat != most_common]
            if candidates:
                individual[idx] = random.choice(candidates)

    def run(self, user_id, generations: int = 30) -> Tuple[List, Dict]:
        """Run the GA for `generations` and return best individual and history.

        Returns (best_individual, stats) where stats contains 'best_fitness' list.
        """
        pop = self.initialize_population()
        history = {'best_fitness': [], 'avg_fitness': []}

        fitnesses = [self.fitness(ind, user_id) for ind in pop]

        for gen in range(generations):
            new_pop = []
            # elitism: keep top 1
            elite_idx = int(np.argmax(fitnesses))
            new_pop.append(pop[elite_idx][:])

            while len(new_pop) < self.population_size:
                parent_a = self.tournament_selection(pop, fitnesses)
                parent_b = self.tournament_selection(pop, fitnesses)
                child1, child2 = self.single_point_crossover(parent_a, parent_b)
                self.mutate(child1)
                self.mutate(child2)
                new_pop.append(child1)
                if len(new_pop) < self.population_size:
                    new_pop.append(child2)

            pop = new_pop
            fitnesses = [self.fitness(ind, user_id) for ind in pop]

            history['best_fitness'].append(float(max(fitnesses)))
            history['avg_fitness'].append(float(np.mean(fitnesses)))

        best_idx = int(np.argmax(fitnesses)) if fitnesses else 0
        best_ind = pop[best_idx] if pop else []
        return best_ind, history
