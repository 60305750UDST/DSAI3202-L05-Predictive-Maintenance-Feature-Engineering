import logging, random, time
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score

logger = logging.getLogger(__name__)

def _evaluate(individual, X, y, estimator, cv, penalty, min_features):
    selected = [i for i,b in enumerate(individual) if b==1]
    if len(selected) < min_features:
        return (1e9,)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = cross_val_score(estimator, X[:,selected], y, cv=cv,
                                  scoring="neg_root_mean_squared_error", n_jobs=1)
    rmse = -scores.mean()
    return (rmse + penalty * (len(selected)/len(individual)) * rmse,)

def genetic_feature_selection(features, target, estimator=None, population_size=80,
                               n_generations=50, cx_prob=0.6, mut_prob=0.2, cv=3,
                               feature_penalty=0.15, min_features=5, seed=42,
                               verbose=True, early_stopping_rounds=10):
    from deap import base, creator, tools
    random.seed(seed)
    np.random.seed(seed)

    common = features.index.intersection(target.index)
    X = features.loc[common].values.astype(np.float32)
    y = target.loc[common].values.astype(np.float32)
    feature_names = features.columns.tolist()
    n_features = X.shape[1]

    if estimator is None:
        try:
            import lightgbm as lgb
            estimator = lgb.LGBMRegressor(n_estimators=100, random_state=seed, n_jobs=1, verbose=-1)
        except ImportError:
            from sklearn.ensemble import RandomForestRegressor
            estimator = RandomForestRegressor(n_estimators=50, n_jobs=1, random_state=seed)

    for name in ["FitnessMin","Individual"]:
        if name in creator.__dict__:
            delattr(creator, name)
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=n_features)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("evaluate", _evaluate, X=X, y=y, estimator=estimator,
                     cv=cv, penalty=feature_penalty, min_features=min_features)

    t0 = time.perf_counter()
    pop = toolbox.population(n=population_size)
    hof = tools.HallOfFame(1)

    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)

    best = hof[0].fitness.values[0]
    no_improve = 0
    history = []

    for gen in range(1, n_generations+1):
        offspring = list(map(toolbox.clone, toolbox.select(pop, len(pop))))
        for c1,c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < cx_prob:
                toolbox.mate(c1,c2)
                del c1.fitness.values, c2.fitness.values
        for mut in offspring:
            if random.random() < mut_prob:
                toolbox.mutate(mut)
                del mut.fitness.values
        for ind in offspring:
            if not ind.fitness.valid:
                ind.fitness.values = toolbox.evaluate(ind)
        pop[:] = offspring
        hof.update(pop)
        gen_best = hof[0].fitness.values[0]
        history.append(gen_best)
        if verbose:
            logger.info("Gen %3d | best=%.4f", gen, gen_best)
        if gen_best < best - 1e-6:
            best = gen_best
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stopping_rounds:
                logger.info("Early stopping at gen %d", gen)
                break

    selected = [feature_names[i] for i,b in enumerate(hof[0]) if b==1]
    elapsed = time.perf_counter()-t0
    logger.info("GA done: %d/%d features | fitness=%.4f | time=%.1fs", len(selected), n_features, best, elapsed)
    return selected, {"n_selected_features": len(selected), "best_fitness": float(best),
                      "runtime_s": round(elapsed,2), "fitness_history": history}

def apply_ga_selection(features, selected_names):
    available = [c for c in selected_names if c in features.columns]
    return features[available]
