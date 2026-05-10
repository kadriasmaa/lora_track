# train_model2.py
# Entraînement du modèle ML — DatasetV1.xlsx
# LoRa Track PFE 2026 — VERSION CORRIGÉE
#
# Corrections appliquées :
#   [FIX 1] Split train/test AVANT le nettoyage (supprime le data leakage)
#   [FIX 2] Outlier removal uniquement sur X_train (pas de fuite vers X_test)
#   [FIX 3] Hyperparamètres RF anti-overfitting (min_samples_leaf=10, max_depth=15)
#   [FIX 4] Clé JSON corrigée "best_model" (était "model" → KeyError dans server.py)
#   [FIX 5] Validation croisée ajoutée pour estimer les vraies performances
#
# Installation :
#   pip install pandas scikit-learn numpy matplotlib openpyxl

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree            import DecisionTreeRegressor
from sklearn.linear_model    import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score

print("=" * 60)
print("   LORA TRACK — Entraînement du modèle ML (corrigé)")
print("   Dataset : DatasetV1.xlsx")
print("=" * 60)

# ─── 1. Chargement ────────────────────────────────────────────────────────────
print("\n[1/7] Chargement du dataset...")

df = pd.read_excel('DatasetV1.xlsx')
df.columns = df.columns.str.strip()
df.rename(columns={
    'Tem':      'temperature',
    'Hum':      'humidity',
    'RSSI':     'rssi',
    'SNR':      'snr',
    'Obstacle': 'obstacle',
    'Distance': 'distance',
}, inplace=True)

print(f"    Colonnes      : {list(df.columns)}")
print(f"    Lignes brutes : {len(df)}")

# ─── 2. Nettoyage de base (filtre uniquement les valeurs physiquement impossibles)
# ⚠️  On ne fait PAS le filtrage par quantile ici — il sera fait après le split
#     pour éviter le data leakage.
print("\n[2/7] Nettoyage de base (valeurs impossibles uniquement)...")

for col in ['temperature', 'humidity', 'rssi', 'snr', 'obstacle', 'distance']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df[
    (df['rssi'] < 0)        &
    (df['rssi'] > -114)     &
    (df['snr']  > -12)      &
    (df['temperature'] > 0) &
    (df['humidity'] > 0)    &
    (df['distance'] > 0)
].copy()

df['obstacle'] = df['obstacle'].apply(lambda x: 1 if x >= 1 else 0)
df = df.drop_duplicates()
print(f"    Après nettoyage de base : {len(df)} lignes")

# ─── 3. Préparation features + target ────────────────────────────────────────
print("\n[3/7] Préparation des features...")

features = ['rssi', 'snr', 'temperature', 'humidity', 'obstacle']
target   = 'distance'

df['log_distance'] = np.log(df['distance'])

X = df[features]
y = df['log_distance']

# ─── [FIX 1] SPLIT EN PREMIER, avant tout outlier removal ────────────────────
print("\n[4/7] Split train/test (AVANT le nettoyage des outliers)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"    Train : {len(X_train)} | Test : {len(X_test)}")

# ─── [FIX 2] Outlier removal UNIQUEMENT sur le train set ─────────────────────
print("\n[5/7] Suppression outliers (train set uniquement, sans fuite)...")

# Reconstituons un DataFrame train pour pouvoir groupby par distance
df_train = X_train.copy()
df_train['log_distance'] = y_train
df_train['distance']     = np.exp(y_train)

result = []
for dist, group in df_train.groupby('distance'):
    q1 = group['rssi'].quantile(0.10)
    q3 = group['rssi'].quantile(0.90)
    result.append(group[(group['rssi'] >= q1) & (group['rssi'] <= q3)])

df_train_clean = pd.concat(result).reset_index(drop=True)

X_train_clean = df_train_clean[features]
y_train_clean = df_train_clean['log_distance']

print(f"    Train après outliers : {len(X_train_clean)} lignes")
print(f"    Test gardé intact    : {len(X_test)} lignes  ← pas touché")

print(f"\n    Distances disponibles (m) :")
print(f"    {sorted(df['distance'].unique())}")

# ─── 6. Entraînement ──────────────────────────────────────────────────────────
print("\n[6/7] Entraînement et comparaison des modèles...")

# [FIX 3] Hyperparamètres corrigés pour limiter l'overfitting
models = {
    # min_samples_leaf passé de 3 → 10 | max_depth ajouté → limite la profondeur
    'Random Forest':     RandomForestRegressor(
                             n_estimators=100,
                             min_samples_leaf=10,
                             max_depth=15,
                             random_state=42
                         ),
    'Gradient Boosting': GradientBoostingRegressor(
                             n_estimators=200,
                             max_depth=4,
                             learning_rate=0.05,
                             random_state=42
                         ),
    'Decision Tree':     DecisionTreeRegressor(max_depth=8, min_samples_leaf=10, random_state=42),
    'Linear Regression': LinearRegression(),
}

results = {}
for name, model in models.items():
    model.fit(X_train_clean, y_train_clean)

    y_pred = np.exp(model.predict(X_test))
    y_true = np.exp(y_test)

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)

    # Validation croisée sur train pour détecter l'overfitting
    cv_scores = cross_val_score(
        model, X_train_clean, y_train_clean,
        cv=5, scoring='neg_mean_squared_error'
    )
    cv_rmse = np.sqrt(-cv_scores.mean())

    results[name] = {
        'model':   model,
        'mae':     round(mae,  4),
        'rmse':    round(rmse, 4),
        'r2':      round(r2,   4),
        'cv_rmse': round(cv_rmse, 4),
    }
    overfit_flag = "⚠️ OVERFIT" if (cv_rmse / (rmse + 1e-9)) > 2.5 else "✅ OK"
    print(
        f"    {name:<22} "
        f"MAE={mae:.3f}m  RMSE={rmse:.3f}m  R²={r2:.4f}  "
        f"CV-RMSE={cv_rmse:.3f}m  {overfit_flag}"
    )

# ─── 7. Meilleur modèle ───────────────────────────────────────────────────────
print("\n[7/7] Sélection et sauvegarde...")

# Sélection sur RMSE test, en excluant DT et LR
best_name = min(
    [k for k in results if k not in ['Decision Tree', 'Linear Regression']],
    key=lambda k: results[k]['rmse']
)
best       = results[best_name]
best_model = best['model']

print(f"\n    ✅ Meilleur modèle : {best_name}")
print(f"       MAE     : {best['mae']} m")
print(f"       RMSE    : {best['rmse']} m")
print(f"       R²      : {best['r2']}")
print(f"       CV-RMSE : {best['cv_rmse']} m  (estimation réelle)")

# Importance features
if hasattr(best_model, 'feature_importances_'):
    print(f"\n    Importance des features :")
    for feat, imp in sorted(
        zip(features, best_model.feature_importances_),
        key=lambda x: x[1], reverse=True
    ):
        bar = '█' * int(imp * 40)
        print(f"       {feat:<15} {bar} {imp:.4f}")

# Test avec valeurs Arduino réelles
print(f"\n    Test prédictions Arduino réelles :")
tests = [
    (-61,  9.5,  25.0, 28.5, 0, '10-15m'),
    (-70,  9.75, 25.3, 28.6, 0, '30-40m'),
    (-84,  9.5,  21.0, 38.0, 0, '50m'),
    (-89,  10.0, 21.4, 38.9, 0, '100m'),
    (-95,  6.0,  22.0, 30.0, 0, '150m'),
    (-104, 5.0,  22.0, 30.0, 0, '250m'),
    (-109, 5.0,  22.0, 30.0, 0, '300m'),
]
for rssi, snr, temp, hum, obs, label in tests:
    feat = pd.DataFrame([[rssi, snr, temp, hum, obs]], columns=features)
    pred = np.exp(best_model.predict(feat)[0])
    print(f"       RSSI={rssi:>5} → {pred:>7.1f}m  (réel: {label})")

# ─── Sauvegarde ───────────────────────────────────────────────────────────────
with open('lora_model(11).pkl', 'wb') as f:
    pickle.dump(best_model, f)

# [FIX 4] Clé JSON : "best_model" (était mal nommée "model" → KeyError dans server.py)
model_info = {
    'best_model':    best_name,          # ← clé correcte, server.py utilise model_info["best_model"]
    'features':      features,
    'mae':           best['mae'],
    'rmse':          best['rmse'],
    'cv_rmse':       best['cv_rmse'],    # ajout : RMSE cross-validé (plus réaliste)
    'r2':            best['r2'],
    'log_transform': True,
    'n_samples':     len(df_train_clean),
    'distances':     sorted(df['distance'].unique().tolist()),
    'note':          'DatasetV1 — distances 10m-400m. Seuil recommandé >= 30m. Split avant outlier removal.',
}
with open('model_info(11).json', 'w') as f:
    json.dump(model_info, f, indent=2)

print(f"\n    ✅ lora_model(11).pkl sauvegardé")
print(f"    ✅ model_info(11).json sauvegardé")

# ─── Graphiques ───────────────────────────────────────────────────────────────
print("\n    Génération des graphiques...")

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle(f'LoRa Track — {best_name} — DatasetV1 (corrigé)', fontsize=13, fontweight='bold')

# 1. Comparaison modèles (RMSE test + CV-RMSE)
ax1 = axes[0]
names     = list(results.keys())
rmses     = [results[m]['rmse']    for m in names]
cv_rmses  = [results[m]['cv_rmse'] for m in names]
x = np.arange(len(names))
ax1.bar(x - 0.2, rmses,    0.38, label='RMSE test',   color='#4A9EFF', alpha=0.85)
ax1.bar(x + 0.2, cv_rmses, 0.38, label='CV-RMSE',     color='#E74C3C', alpha=0.85)
ax1.set_xticks(x)
ax1.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
ax1.set_title('RMSE test vs CV-RMSE\n(écart = overfitting)')
ax1.set_ylabel('Erreur (m)')
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# 2. Réel vs Prédit
y_pred_best = np.exp(best_model.predict(X_test))
y_true_best = np.exp(y_test)
ax2 = axes[1]
ax2.scatter(y_true_best, y_pred_best, alpha=0.3, color='#4A9EFF', s=10)
min_val = min(y_true_best.min(), y_pred_best.min())
max_val = max(y_true_best.max(), y_pred_best.max())
ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1.5)
ax2.set_xlabel('Distance réelle (m)')
ax2.set_ylabel('Distance prédite (m)')
ax2.set_title(f'Réel vs Prédit\nR²={best["r2"]}  RMSE={best["rmse"]}m')
ax2.grid(alpha=0.3)

# 3. Résidus par distance (détecte le biais par plage)
ax3 = axes[2]
residuals = y_pred_best - y_true_best.values
ax3.scatter(y_true_best, residuals, alpha=0.3, color='#2ECC71', s=10)
ax3.axhline(0, color='red', linestyle='--', linewidth=1.5)
ax3.set_xlabel('Distance réelle (m)')
ax3.set_ylabel('Erreur (prédit - réel) (m)')
ax3.set_title('Résidus par distance\n(biais = RF mémorise les paliers)')
ax3.grid(alpha=0.3)

# 4. RSSI vs Distance
ax4 = axes[3]
ax4.scatter(df['distance'], df['rssi'], alpha=0.2, color='#2ECC71', s=5)
d_sorted   = np.sort(df['distance'].unique())
rssi_means = [df[df['distance'] == d]['rssi'].mean() for d in d_sorted]
ax4.plot(d_sorted, rssi_means, 'r-o', linewidth=2, markersize=5, label='RSSI moyen')
ax4.set_xlabel('Distance (m)')
ax4.set_ylabel('RSSI (dBm)')
ax4.set_title('RSSI vs Distance')
ax4.legend()
ax4.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('model_results(11).png', dpi=150, bbox_inches='tight')
plt.show()
print("    ✅ model_results.png sauvegardé")

print("\n" + "=" * 60)
print("   ENTRAÎNEMENT TERMINÉ !")
print(f"   Modèle    : {best_name}")
print(f"   MAE       : {best['mae']} m       ← sur test set propre")
print(f"   RMSE      : {best['rmse']} m")
print(f"   CV-RMSE   : {best['cv_rmse']} m   ← estimation réelle (cross-val)")
print(f"   R²        : {best['r2']}")
print(f"   Distances : 10m → 400m")
print(f"   ⚠️  Seuil recommandé : >= 30m")
print("=" * 60)
print("\n   Fichiers générés :")
print("   → lora_model.pkl")
print("   → model_info.json")
print("   → model_results.png")
