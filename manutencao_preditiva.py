"""
Manutenção Preditiva - AI4I 2020 Predictive Maintenance Dataset
----------------------------------------------------------------
Dataset: https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020
         (também no UCI: https://archive.ics.uci.edu/dataset/601)

Uso:
    python manutencao_preditiva.py ai4i2020.csv

Dependências:
    pip install pandas numpy scikit-learn matplotlib joblib
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve, average_precision_score, roc_auc_score,
)
from sklearn.inspection import permutation_importance

SEED = 42
CSV = sys.argv[1] if len(sys.argv) > 1 else "ai4i2020.csv"

# ---------------------------------------------------------------- 1. Dados
df = pd.read_csv(CSV)
# Padroniza nomes (remove colchetes/unidades)
df.columns = (df.columns.str.replace(r"\[.*?\]", "", regex=True)
                        .str.strip().str.replace(" ", "_").str.lower())
# -> air_temperature, process_temperature, rotational_speed, torque, tool_wear,
#    machine_failure, twf, hdf, pwf, osf, rnf, type, product_id, udi

print(f"Registros: {len(df)} | Taxa de falha: {df['machine_failure'].mean():.2%}")

# ------------------------------------------------- 2. Engenharia de atributos
# ATENÇÃO: TWF, HDF, PWF, OSF, RNF são os *tipos* de falha (vazamento de alvo).
# Eles são descartados: o modelo deve prever a falha só com sensores.
df["temp_diff"] = df["process_temperature"] - df["air_temperature"]   # dissipação de calor
df["power_w"] = df["torque"] * df["rotational_speed"] * 2 * np.pi / 60  # potência mecânica
df["wear_torque"] = df["tool_wear"] * df["torque"]                    # sobrecarga (OSF)
df["type_enc"] = df["type"].map({"L": 0, "M": 1, "H": 2})

FEATURES = ["air_temperature", "process_temperature", "rotational_speed",
            "torque", "tool_wear", "temp_diff", "power_w", "wear_torque", "type_enc"]
X, y = df[FEATURES], df["machine_failure"]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

# ---------------------------------------------------------------- 3. Modelos
# Classe desbalanceada (~3% falhas) -> class_weight="balanced" + métricas PR.
modelos = {
    "Regressão Logística": Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED),
}

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
print("\n== Validação cruzada (Average Precision) ==")
for nome, m in modelos.items():
    s = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="average_precision", n_jobs=-1)
    print(f"{nome:22s} {s.mean():.3f} ± {s.std():.3f}")

# ------------------------------------------- 4. Modelo final + limiar de decisão
modelo = modelos["Random Forest"].fit(X_tr, y_tr)
proba = modelo.predict_proba(X_te)[:, 1]

# Em manutenção, perder uma falha (FN) custa mais que um alarme falso (FP).
# Escolhemos o limiar que maximiza F2 (dá mais peso ao recall).
prec, rec, thr = precision_recall_curve(y_te, proba)
f2 = 5 * prec * rec / np.clip(4 * prec + rec, 1e-9, None)
limiar = thr[np.argmax(f2[:-1])]
pred = (proba >= limiar).astype(int)

print(f"\n== Teste (limiar = {limiar:.2f}) ==")
print(f"ROC-AUC: {roc_auc_score(y_te, proba):.3f} | "
      f"PR-AUC: {average_precision_score(y_te, proba):.3f}")
print(classification_report(y_te, pred, target_names=["Normal", "Falha"], digits=3))

# ------------------------------------------------------------- 5. Gráficos
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))

ConfusionMatrixDisplay(confusion_matrix(y_te, pred),
                       display_labels=["Normal", "Falha"]).plot(ax=ax[0], colorbar=False)
ax[0].set_title("Matriz de confusão")

ax[1].plot(rec, prec)
ax[1].set(xlabel="Recall", ylabel="Precisão", title="Curva Precisão-Recall")
ax[1].grid(alpha=.3)

imp = permutation_importance(modelo, X_te, y_te, scoring="average_precision",
                             n_repeats=10, random_state=SEED, n_jobs=-1)
ordem = imp.importances_mean.argsort()
ax[2].barh(np.array(FEATURES)[ordem], imp.importances_mean[ordem])
ax[2].set_title("Importância (permutação)")

plt.tight_layout()
plt.savefig("resultados.png", dpi=130)
print("Gráficos salvos em resultados.png")

# ---------------------------------------------------------------- 6. Salvar
joblib.dump({"modelo": modelo, "features": FEATURES, "limiar": float(limiar)},
            "modelo_manutencao.joblib")


def prever(air_temp_k, process_temp_k, rpm, torque_nm, tool_wear_min, tipo="M"):
    """Retorna (probabilidade_de_falha, alerta) para uma leitura de sensores."""
    art = joblib.load("modelo_manutencao.joblib")
    linha = pd.DataFrame([{
        "air_temperature": air_temp_k, "process_temperature": process_temp_k,
        "rotational_speed": rpm, "torque": torque_nm, "tool_wear": tool_wear_min,
        "temp_diff": process_temp_k - air_temp_k,
        "power_w": torque_nm * rpm * 2 * np.pi / 60,
        "wear_torque": tool_wear_min * torque_nm,
        "type_enc": {"L": 0, "M": 1, "H": 2}[tipo],
    }])[art["features"]]
    p = art["modelo"].predict_proba(linha)[0, 1]
    return p, p >= art["limiar"]


if __name__ == "__main__":
    p, alerta = prever(300.0, 310.5, 1350, 62.0, 210, "L")
    print(f"\nExemplo: prob. de falha = {p:.1%} -> {'ALERTA: agendar manutenção' if alerta else 'OK'}")
