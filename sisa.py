# =============================
# SISA (Sharded, Isolated, Sliced, Aggregated) - Logistic Regression
# =============================

import numpy as np
import pandas as pd

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier


# -----------------------------
# Utils: shard assignment stable
# -----------------------------
def stable_shard_id(index_value: int, n_shards: int, seed: int = 42) -> int:
    """
    Donne un shard_id stable pour un index pandas (même si tu supprimes des lignes).
    On évite rng.integers dépendant de la longueur du dataset.
    """
    x = (int(index_value) ^ (seed * 2654435761)) & 0xFFFFFFFF
    return int(x % n_shards)


def make_logreg(random_state: int = 42) -> LogisticRegression:
    """
    'saga' gère bien warm_start. On reste en L2.
    """
    return LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="saga",
        class_weight="balanced",
        max_iter=2000,
        random_state=random_state,
        warm_start=True,
        n_jobs=-1,
    )


@dataclass
class SliceCheckpoint:
    coef_: np.ndarray
    intercept_: np.ndarray


@dataclass
class SisaShard:
    shard_id: int
    scaler: StandardScaler
    model: LogisticRegression
    slice_edges: np.ndarray                 # boundaries sur l'ordre du shard
    ordered_index: np.ndarray               # index pandas ordonné (dans le shard)
    checkpoints: List[SliceCheckpoint]      # checkpoint après chaque slice (len = n_slices)


# -----------------------------
# Entraînement d'un shard en slices + checkpoints
# -----------------------------

def train_shard_with_slices(
    X_shard: pd.DataFrame,
    y_shard: pd.Series,
    shard_id: int,
    n_slices: int = 5,
    random_state: int = 42
) -> SisaShard:
    # 1) Shuffle stable dans le shard (IMPORTANT)
    rng = np.random.default_rng(random_state + shard_id)
    perm = rng.permutation(X_shard.index.to_numpy())
    Xs = X_shard.loc[perm]
    ys = y_shard.loc[perm]
    ordered_index = Xs.index.to_numpy()

    scaler = StandardScaler()
    Xs_scaled = scaler.fit_transform(Xs)

    n = len(Xs_scaled)
    slice_edges = np.linspace(0, n, n_slices + 1, dtype=int)

    model = make_logreg(random_state=random_state)
    checkpoints: List[SliceCheckpoint] = []

    # Si le shard entier n'a qu'une classe -> fallback Dummy
    unique_all = np.unique(ys.to_numpy())
    if unique_all.size < 2:
        # on fabrique un "modèle" compatible predict_proba
        dummy = DummyClassifier(strategy="constant", constant=unique_all[0])
        dummy.fit(Xs_scaled, ys.to_numpy())

        # checkpoints factices (pas utilisés mais on garde la structure)
        for _ in range(n_slices):
            checkpoints.append(SliceCheckpoint(coef_=np.zeros((1, X_shard.shape[1])), intercept_=np.zeros(1)))

        return SisaShard(
            shard_id=shard_id,
            scaler=scaler,
            model=dummy,  # type: ignore
            slice_edges=slice_edges,
            ordered_index=ordered_index,
            checkpoints=checkpoints
        )

    # 2) Entraînement slice par slice, mais on ne fit que si >=2 classes
    fitted_once = False
    for s in range(n_slices):
        end = slice_edges[s + 1]
        X_acc = Xs_scaled[:end]
        y_acc = ys.iloc[:end].to_numpy()

        if np.unique(y_acc).size < 2:
            # pas assez de classes -> on saute le fit, checkpoint = dernier état (ou vide)
            if fitted_once:
                checkpoints.append(SliceCheckpoint(coef_=model.coef_.copy(), intercept_=model.intercept_.copy()))
            else:
                # pas encore de fit: checkpoint placeholder
                checkpoints.append(SliceCheckpoint(coef_=np.zeros((1, X_shard.shape[1])), intercept_=np.zeros(1)))
            continue

        model.fit(X_acc, y_acc)
        fitted_once = True
        checkpoints.append(SliceCheckpoint(coef_=model.coef_.copy(), intercept_=model.intercept_.copy()))

    # Si on n'a jamais pu fitter (cas rare si slices trop petites), on force fit sur tout le shard
    if not fitted_once:
        model.fit(Xs_scaled, ys.to_numpy())
        checkpoints = [SliceCheckpoint(coef_=model.coef_.copy(), intercept_=model.intercept_.copy()) for _ in range(n_slices)]

    return SisaShard(
        shard_id=shard_id,
        scaler=scaler,
        model=model,
        slice_edges=slice_edges,
        ordered_index=ordered_index,
        checkpoints=checkpoints
    )


# -----------------------------
# Train SISA (tous les shards)
# -----------------------------
def train_sisa(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_shards: int = 5,
    n_slices: int = 5,
    seed: int = 42
) -> Tuple[List[SisaShard], Dict[int, int]]:
    # mapping index -> shard_id (stable)
    index_to_shard = {int(idx): stable_shard_id(int(idx), n_shards, seed) for idx in X_train.index}

    shards: List[SisaShard] = []
    for sid in range(n_shards):
        shard_idx = [idx for idx, s in index_to_shard.items() if s == sid]
        X_sh = X_train.loc[shard_idx]
        y_sh = y_train.loc[shard_idx]
        shards.append(train_shard_with_slices(X_sh, y_sh, shard_id=sid, n_slices=n_slices, random_state=seed))

    return shards, index_to_shard


# -----------------------------
# Agrégation (moyenne des proba)
# -----------------------------
def predict_sisa(shards: List[SisaShard], X_test: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
    probas = []
    for sh in shards:
        Xt = sh.scaler.transform(X_test)
        probas.append(sh.model.predict_proba(Xt)[:, 1])
    p_mean = np.mean(np.vstack(probas), axis=0)
    return (p_mean >= threshold).astype(int)


def eval_sisa(shards: List[SisaShard], X_test: pd.DataFrame, y_test: pd.Series, title: str = "SISA"):
    y_pred = predict_sisa(shards, X_test)
    print(f"\n--- {title} ---")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))


# -----------------------------
# Trouver la slice d'un index dans un shard
# -----------------------------
def find_slice_id_in_shard(shard: SisaShard, removed_index: int) -> Optional[int]:
    pos = np.where(shard.ordered_index == removed_index)[0]
    if len(pos) == 0:
        return None
    p = int(pos[0])
    # slice s telle que edges[s] <= p < edges[s+1]
    edges = shard.slice_edges
    s = int(np.searchsorted(edges, p, side="right") - 1)
    s = max(0, min(s, len(edges) - 2))
    return s


# -----------------------------
# Retrain d'un shard à partir d'une slice k
# (en repartant du checkpoint k-1)
# -----------------------------
def retrain_shard_from_slice(
    old_shard: SisaShard,
    X_train_minus: pd.DataFrame,
    y_train_minus: pd.Series,
    start_slice: int,
    n_slices: int,
    seed: int = 42
) -> SisaShard:
    sid = old_shard.shard_id

    # Reconstruire le shard dataset (après suppression) en gardant la même règle d'assignation stable
    shard_idx = [idx for idx in X_train_minus.index if stable_shard_id(int(idx), n_shards=len(set([sh.shard_id for sh in [old_shard]])) or 1, seed=seed) == sid]
    # La ligne au-dessus ne marche pas si on ne connaît pas n_shards.
    # => On déduit n_shards autrement : on le passe via une variable globale ou on le récupère via l'appelant.
    # Pour éviter ça, on va ignorer cette déduction et reconstruire via l'ordre old_shard.ordered_index filtré :

    shard_idx = [int(idx) for idx in old_shard.ordered_index if idx in X_train_minus.index]
    X_sh = X_train_minus.loc[shard_idx].sort_index()
    y_sh = y_train_minus.loc[X_sh.index]

    # Refit scaler (isolé) sur le shard après suppression (c'est le plus propre)
    scaler = StandardScaler()
    Xs_scaled = scaler.fit_transform(X_sh)

    n = len(Xs_scaled)
    slice_edges = np.linspace(0, n, n_slices + 1, dtype=int)

    model = make_logreg(random_state=seed)
    checkpoints: List[SliceCheckpoint] = []

    # Si start_slice > 0 : on initialise avec checkpoint start_slice-1,
    # mais ATTENTION: le shard a changé (suppression) => le checkpoint n'est plus "exact".
    # En SISA pratique, on réentraîne à partir de la slice touchée (approx), et c'est ok.
    # On applique quand même warm start via coef/intercept si dimensions identiques.
    if start_slice > 0 and len(old_shard.checkpoints) >= start_slice:
        ck = old_shard.checkpoints[start_slice - 1]
        # Initialiser le modèle avec les anciens poids (si compatible)
        model.classes_ = np.array([0, 1])  # supposant labels binaires 0/1
        model.coef_ = ck.coef_.copy()
        model.intercept_ = ck.intercept_.copy()

        # Re-créer des checkpoints "placeholders" jusqu'à start_slice-1
        for s in range(start_slice):
            checkpoints.append(SliceCheckpoint(coef_=model.coef_.copy(), intercept_=model.intercept_.copy()))

    # Refit slice par slice à partir de start_slice
    for s in range(start_slice, n_slices):
        end = slice_edges[s + 1]
        X_acc = Xs_scaled[:end]
        y_acc = y_sh.iloc[:end].to_numpy()

        model.fit(X_acc, y_acc)

        # compléter checkpoints
        if len(checkpoints) <= s:
            checkpoints.append(SliceCheckpoint(coef_=model.coef_.copy(), intercept_=model.intercept_.copy()))
        else:
            checkpoints[s] = SliceCheckpoint(coef_=model.coef_.copy(), intercept_=model.intercept_.copy())

    return SisaShard(
        shard_id=sid,
        scaler=scaler,
        model=model,
        slice_edges=slice_edges,
        ordered_index=X_sh.index.to_numpy(),
        checkpoints=checkpoints
    )


# -----------------------------
# Unlearning SISA:
# - identifier shards touchés
# - pour chaque shard touché, trouver slice minimale impactée
# - retrain uniquement depuis cette slice
# -----------------------------
def sisa_unlearn(
    shards_full: List[SisaShard],
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    removed_real_index: np.ndarray,
    n_slices: int = 5,
    seed: int = 42
) -> List[SisaShard]:
    removed_real_index = np.array(removed_real_index, dtype=int)

    # dataset après suppression
    X_minus = X_train_full.drop(index=removed_real_index, errors="ignore")
    y_minus = y_train_full.drop(index=removed_real_index, errors="ignore")

    # shards touchés + slice min
    touched: Dict[int, int] = {}  # shard_id -> min_slice
    for ridx in removed_real_index:
        for sh in shards_full:
            s = find_slice_id_in_shard(sh, int(ridx))
            if s is not None:
                if sh.shard_id not in touched:
                    touched[sh.shard_id] = s
                else:
                    touched[sh.shard_id] = min(touched[sh.shard_id], s)

    # reconstruire liste shards
    new_shards: List[SisaShard] = []
    for sh in shards_full:
        if sh.shard_id in touched:
            start_slice = touched[sh.shard_id]
            new_sh = retrain_shard_from_slice(
                old_shard=sh,
                X_train_minus=X_minus,
                y_train_minus=y_minus,
                start_slice=start_slice,
                n_slices=n_slices,
                seed=seed
            )
            new_shards.append(new_sh)
        else:
            new_shards.append(sh)

    return new_shards

