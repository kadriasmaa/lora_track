# train_model.py
# Entraînement du modèle ML — DatasetV1.xlsx
# LoRa Track PFE 2026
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
from sklearn.model_selection import train_test_split
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score

print("=" * 60)
print("   LORA TRACK — Entraînement du modèle ML")
print("   Dataset : DatasetV1.xlsx")
print("=" * 60)

# ─── 1. Chargement ────────────────────────────────────────────────────────────
print("\n[1/6] Chargement du dataset...")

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

# ─── 2. Nettoyage ─────────────────────────────────────────────────────────────
print("\n[2/6] Nettoyage des données...")

for col in ['temperature','humidity','rssi','snr','obstacle','distance']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Supprime valeurs aberrantes
df = df[
    (df['rssi'] < 0)        &   # RSSI positif = aberrant
    (df['rssi'] > -114)     &   # RSSI trop faible = aberrant
    (df['snr']  > -12)      &   # SNR aberrant
    (df['temperature'] > 0) &   # Température nulle = capteur défaillant
    (df['humidity'] > 0)    &   # Humidité nulle = capteur défaillant
    (df['distance'] > 0)        # Distance nulle = aberrante
].copy()

# Normalise obstacle : 0 ou 1
df['obstacle'] = df['obstacle'].apply(lambda x: 1 if x >= 1 else 0)

# Supprime doublons
df = df.drop_duplicates()
print(f"    Après nettoyage : {len(df)} lignes")

# Supprime outliers RSSI par distance (garde 80% central)
result = []
for dist, group in df.groupby('distance'):
    q1 = group['rssi'].quantile(0.10)
    q3 = group['rssi'].quantile(0.90)
    result.append(group[(group['rssi'] >= q1) & (group['rssi'] <= q3)])
df = pd.concat(result).reset_index(drop=True)
print(f"    Après outliers  : {len(df)} lignes")

print(f"\n    Distances disponibles (m) :")
print(f"    {sorted(df['distance'].unique())}")

print(f"\n    Distribution RSSI par distance :")
print(df.groupby('distance')['rssi'].agg(['count','mean','std']).round(2).to_string())

# ─── 3. Analyse ───────────────────────────────────────────────────────────────
print("\n[3/6] Analyse du dataset...")

corr = df['rssi'].corr(np.log(df['distance']))
print(f"    Corrélation RSSI ↔ log(distance) : {corr:.4f}")
print(f"    Plage RSSI    : {df['rssi'].min():.0f} → {df['rssi'].max():.0f} dBm")
print(f"    Plage SNR     : {df['snr'].min():.1f} → {df['snr'].max():.1f} dB")
print(f"    Plage distance: {df['distance'].min():.0f} → {df['distance'].max():.0f} m")

# ─── 4. Préparation ───────────────────────────────────────────────────────────
print("\n[4/6] Préparation des features...")

features = ['rssi', 'snr', 'temperature', 'humidity', 'obstacle']
target   = 'distance'

# log(distance) comme target → meilleure précision sur grande plage
df['log_distance'] = np.log(df['distance'])

X = df[features]
y = df['log_distance']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"    Train : {len(X_train)} | Test : {len(X_test)}")

# ─── 5. Entraînement ──────────────────────────────────────────────────────────
print("\n[5/6] Entraînement et comparaison des modèles...")

models = {
    'Random Forest':     RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, max_depth=5, random_state=42),
    'Decision Tree':     DecisionTreeRegressor(max_depth=10, random_state=42),
    'Linear Regression': LinearRegression(),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = np.exp(model.predict(X_test))
    y_true = np.exp(y_test)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    results[name] = {
        'model': model,
        'mae':   round(mae,  4),
        'rmse':  round(rmse, 4),
        'r2':    round(r2,   4),
    }
    print(f"    {name:<22} MAE={mae:.4f}m  RMSE={rmse:.4f}m  R²={r2:.4f}")

# ─── 6. Meilleur modèle ───────────────────────────────────────────────────────
print("\n[6/6] Sélection et sauvegarde...")

best_name = min(
    [k for k in results if k not in ['Decision Tree', 'Linear Regression']],
    key=lambda k: results[k]['rmse']
)
best       = results[best_name]
best_model = best['model']

print(f"\n    ✅ Meilleur modèle : {best_name}")
print(f"       MAE  : {best['mae']} m")
print(f"       RMSE : {best['rmse']} m")
print(f"       R²   : {best['r2']}")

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
    (-61, 9.5,  25.0, 28.5, 0, '10-15m'),
    (-70, 9.75, 25.3, 28.6, 0, '30-40m'),
    (-84, 9.5,  21.0, 38.0, 0, '50m'),
    (-89, 10.0, 21.4, 38.9, 0, '100m'),
    (-95, 6.0,  22.0, 30.0, 0, '150m'),
    (-104, 5.0, 22.0, 30.0, 0, '250m'),
    (-109, 5.0, 22.0, 30.0, 0, '300m'),
]
for rssi, snr, temp, hum, obs, label in tests:
    feat = pd.DataFrame([[rssi, snr, temp, hum, obs]], columns=features)
    pred = np.exp(best_model.predict(feat)[0])
    print(f"       RSSI={rssi:>5} → {pred:>7.1f}m  (réel: {label})")

# Sauvegarde
with open('lora_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

model_info = {
    'best_model':    best_name,
    'features':      features,
    'mae':           best['mae'],
    'rmse':          best['rmse'],
    'r2':            best['r2'],
    'log_transform': True,
    'n_samples':     len(df),
    'distances':     sorted(df['distance'].unique().tolist()),
    'note':          'DatasetV1 — distances 10m-400m. Seuil recommandé >= 30m.',
}
with open('model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)

print(f"\n    ✅ lora_model.pkl sauvegardé")
print(f"    ✅ model_info.json sauvegardé")

# ─── Graphiques ───────────────────────────────────────────────────────────────
print("\n    Génération des graphiques...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(f'LoRa Track — {best_name} — DatasetV1', fontsize=13, fontweight='bold')

# 1. Comparaison modèles
ax1 = axes[0]
names = list(results.keys())
maes  = [results[m]['mae']  for m in names]
rmses = [results[m]['rmse'] for m in names]
x = np.arange(len(names))
ax1.bar(x - 0.2, maes,  0.4, label='MAE',  color='#4A9EFF', alpha=0.8)
ax1.bar(x + 0.2, rmses, 0.4, label='RMSE', color='#E74C3C', alpha=0.8)
ax1.set_xticks(x)
ax1.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
ax1.set_title('Comparaison des modèles')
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
ax2.set_title(f'Réel vs Prédit\nR²={best["r2"]}')
ax2.grid(alpha=0.3)

# 3. RSSI vs Distance
ax3 = axes[2]
ax3.scatter(df['distance'], df['rssi'], alpha=0.2, color='#2ECC71', s=5)
d_sorted   = np.sort(df['distance'].unique())
rssi_means = [df[df['distance'] == d]['rssi'].mean() for d in d_sorted]
ax3.plot(d_sorted, rssi_means, 'r-o', linewidth=2, markersize=5, label='RSSI moyen')
ax3.set_xlabel('Distance (m)')
ax3.set_ylabel('RSSI (dBm)')
ax3.set_title('RSSI vs Distance')
ax3.legend()
ax3.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('model_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("    ✅ model_results.png sauvegardé")

print("\n" + "=" * 60)
print("   ENTRAÎNEMENT TERMINÉ !")
print(f"   Modèle    : {best_name}")
print(f"   MAE       : {best['mae']} m")
print(f"   RMSE      : {best['rmse']} m")
print(f"   R²        : {best['r2']}")
print(f"   Distances : 10m → 400m")
print(f"   ⚠️  Seuil recommandé : >= 30m")
print("=" * 60)
print("\n   Fichiers générés :")
print("   → lora_model.pkl")
print("   → model_info.json")
print("   → model_results.png")