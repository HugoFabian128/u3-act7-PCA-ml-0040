# =====================================================
# Autor: Hugo Fabian
# Número de control: 0040
# EJERCICIO 17: Predicción de NIVEL DEL RÍO a partir de DÍAS DE LLUVIA
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 25 registros de temporada de lluvias)
np.random.seed(17)  # Semilla 17 para reproducibilidad
# Días acumulados de lluvia (entre 1 y 30 días)
dias_lluvia = np.random.uniform(1, 30, 25)

# Nivel del río en metros: nivel base de 1.50 m + sube ~0.18 m por cada día de lluvia + ruido
nivel_rio = 1.50 + 0.18 * dias_lluvia + np.random.normal(0, 0.35, 25)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Dias_Lluvia': dias_lluvia,
    'Nivel_Rio_m': nivel_rio
})

print("📊 Primeros 5 datos registrados:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (Días de lluvia), y = salida (Nivel del río)
X = datos[['Dias_Lluvia']]   # Matriz (doble corchete)
y = datos['Nivel_Rio_m']     # Vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=17
)
# test_size=0.2 -> 80% para entrenar (20 datos), 20% para probar (5 datos)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # El modelo aprende la relación lineal

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.4f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.4f}")
print(f"📐 Fórmula aprendida: Nivel_Rio = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Dias_Lluvia")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevos_dias = np.array([[22]])  # Ejemplo: tras 22 días de lluvia
nivel_predicho = modelo.predict(nuevos_dias)
print(f"\n🌧️ Tras 22 días de lluvia, el nivel del río predicho es: {nivel_predicho[0]:.2f} metros")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Dias_Lluvia'], y=y_train,
                color='dodgerblue', s=80, label='Entrenamiento (80%)')
sns.scatterplot(x=X_test['Dias_Lluvia'], y=y_test,
                color='crimson', s=90, label='Prueba (20%)', marker='X')

# Línea de regresión
x_linea = np.linspace(1, 30, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea de Regresión (Modelo)')

# Punto de la predicción nueva
plt.scatter(22, nivel_predicho, color='orange',
            s=180, marker='*', zorder=5, label='Nueva predicción (22 días)')

plt.title('🌊 Predicción del Nivel del Río a partir de Días de Lluvia\nHugo Fabian - 0040', fontsize=13, fontweight='bold')
plt.xlabel('Días de lluvia acumulados')
plt.ylabel('Nivel del río (metros)')
plt.legend()
plt.tight_layout()
plt.savefig('grafica_nivel_rio-0040.png')  # Guarda la imagen automáticamente
plt.show()

# =====================================================
# Fin del programa - Elaborado por: Hugo Fabian (0040)
# =====================================================
print("\n✅ Fin del programa - Elaborado por: Hugo Fabian | Número de control: 0040")