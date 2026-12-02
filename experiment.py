"""Общий протокол экспериментов для пяти лабораторных работ."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, mean_absolute_error, r2_score,
    roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TASKS = {"Musk": "classification", "SkillCraft1": "regression"}
PRIMARY = {"Musk": "Balanced accuracy", "SkillCraft1": "MAE"}


@dataclass
class Dataset:
    features: pd.DataFrame
    target: np.ndarray
    train: np.ndarray
    test: np.ndarray
    folds: list
    groups: np.ndarray | None = None


def load_datasets():
    musk = pd.read_csv(ROOT / "data/musk.csv")
    group = musk["molecule_name"].to_numpy()
    labels = musk.groupby("molecule_name", sort=True)["class"]
    assert labels.nunique().eq(1).all()
    molecules = labels.first()
    train_ids, test_ids = train_test_split(
        molecules.index.to_numpy(), test_size=.25, random_state=SEED, stratify=molecules,
    )
    train = np.flatnonzero(np.isin(group, train_ids))
    test = np.flatnonzero(np.isin(group, test_ids))
    assert not set(group[train]) & set(group[test])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = [
        (np.flatnonzero(np.isin(group, train_ids[left])),
         np.flatnonzero(np.isin(group, train_ids[right])))
        for left, right in cv.split(train_ids, molecules.loc[train_ids])
    ]
    for left, right in folds:
        assert not set(group[left]) & set(group[right])
        assert not np.intersect1d(test, np.r_[left, right]).size
    musk_data = Dataset(
        musk[[f"f{i}" for i in range(1, 167)]], musk["class"].to_numpy(),
        train, test, folds, group,
    )

    skill = pd.read_csv(ROOT / "data/SkillCraft1_Dataset.csv", na_values="?")
    assert skill["GameID"].is_unique and skill["ActionLatency"].notna().all()
    train, test = train_test_split(np.arange(len(skill)), test_size=.25, random_state=SEED)
    cv = KFold(5, shuffle=True, random_state=SEED)
    skill_data = Dataset(
        skill.drop(columns=["GameID", "ActionLatency"]), skill["ActionLatency"].to_numpy(),
        train, test, [(train[left], train[right]) for left, right in cv.split(train)],
    )
    return {"Musk": musk_data, "SkillCraft1": skill_data}


def describe(data):
    rows = []
    for name, dataset in data.items():
        if dataset.groups is None:
            train_units, test_units = len(dataset.train), len(dataset.test)
        else:
            train_units = np.unique(dataset.groups[dataset.train]).size
            test_units = np.unique(dataset.groups[dataset.test]).size
        rows.append({
            "Набор": name, "Строк": len(dataset.target),
            "Признаков": dataset.features.shape[1], "Пропусков": dataset.features.isna().sum().sum(),
            "Объектов train": train_units, "Объектов test": test_units,
            "Строк train": len(dataset.train), "Строк test": len(dataset.test),
        })
    return pd.DataFrame(rows).set_index("Набор")


@dataclass(frozen=True)
class Config:
    name: str
    params: dict = field(default_factory=dict)
    scale: bool = False
    pca: bool = False
    log_target: bool = False


def design(config, features_train, features_eval):
    # Обучаем преобразования только на строках текущей обучающей части.
    steps = [("median", SimpleImputer(strategy="median"))]
    if config.scale or config.pca:
        steps.append(("scale", StandardScaler()))
    if config.pca:
        steps.append(("pca", PCA(n_components=20, svd_solver="full")))
    pipeline = Pipeline(steps)
    return pipeline.fit_transform(features_train), pipeline.transform(features_eval)


def model_scores(name, dataset, train, test, config, model_factory):
    x_train, x_eval = design(config, dataset.features.iloc[train], dataset.features.iloc[test])
    model = model_factory(TASKS[name], config.params)
    y = dataset.target[train]
    model.fit(x_train, np.log1p(y) if config.log_target else y)
    observed = dataset.target[test]
    if name == "Musk":
        scores = model.predict_proba(x_eval)[:, 1]
        # Максимум вероятностей реализует правило «хотя бы одна конформация».
        molecules = pd.DataFrame({
            "molecule": dataset.groups[test], "observed": observed, "score": scores,
        }).groupby("molecule", sort=False).max()
        observed, scores = molecules["observed"], molecules["score"]
        predicted = scores > .5
        return {
            "Balanced accuracy": balanced_accuracy_score(observed, predicted),
            "F1": f1_score(observed, predicted, zero_division=0),
            "ROC AUC": roc_auc_score(observed, scores),
            "Sensitivity": ((predicted == 1) & (observed == 1)).sum() / (observed == 1).sum(),
            "Specificity": ((predicted == 0) & (observed == 0)).sum() / (observed == 0).sum(),
        }
    predicted = model.predict(x_eval)
    if config.log_target:
        predicted = np.expm1(predicted)
    return {"MAE": mean_absolute_error(observed, predicted),
            "RMSE": root_mean_squared_error(observed, predicted),
            "R²": r2_score(observed, predicted)}


def search(data, configs, model_factory):
    rows, selected = [], {}
    for name, dataset in data.items():
        best_score = -np.inf
        primary = PRIMARY[name]
        for config in configs[name]:
            scores = [
                model_scores(name, dataset, left, right, config, model_factory)[primary]
                for left, right in dataset.folds
            ]
            average = np.mean(scores)
            rows.append({"Набор": name, "Гипотеза": config.name,
                         "Параметры": json.dumps(config.params, ensure_ascii=False),
                         "Среднее CV": average, "SD CV": np.std(scores, ddof=1),
                         **{f"Фолд {i}": score for i, score in enumerate(scores, 1)}})
            utility = average if name == "Musk" else -average
            if utility > best_score + 1e-10:
                best_score, selected[name] = utility, config
    return pd.DataFrame(rows), selected


def evaluate(data, configs, model_factory, lab, variant):
    return pd.DataFrame([
        {"Лабораторная": lab, "Набор": name, "Вариант": variant,
         "Конфигурация": configs[name].name,
         **model_scores(name, dataset, dataset.train, dataset.test, configs[name], model_factory)}
        for name, dataset in data.items()
    ])


def save_results(lab, *tables):
    RESULTS.mkdir(exist_ok=True)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(RESULTS / f"lab_{lab:02}.csv", index=False, float_format="%.10g")
    return table


def primary_report(table, left, right):
    indexed = table.set_index(["Набор", "Вариант"])
    rows = []
    for name, metric in PRIMARY.items():
        first = indexed.loc[(name, left), metric]
        second = indexed.loc[(name, right), metric]
        rows.append({
            "Набор": name, "Метрика": metric, left: first, right: second,
            "Разность (правый − левый)": second - first,
        })
    return pd.DataFrame(rows).set_index("Набор")


def describe_change(table, left, right):
    for name, row in primary_report(table, left, right).iterrows():
        delta = row["Разность (правый − левый)"]
        improved = delta > 0 if name == "Musk" else delta < 0
        effect = "без изменения" if abs(delta) < 1e-8 else (
            "качество выросло" if improved else "качество снизилось"
        )
        print(f"{name}, {row['Метрика']}: {row[left]:.4f} → {row[right]:.4f}; {effect}.")


def dummy_factory(task, params):
    if task == "classification":
        return DummyClassifier(strategy="most_frequent")
    return DummyRegressor(strategy="median")
