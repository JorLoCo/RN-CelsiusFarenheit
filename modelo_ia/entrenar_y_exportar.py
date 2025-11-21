import tensorflow as tf
import numpy as np
import os
import sys
import subprocess

# 1. PREPARAR LOS DATOS
# Datos de entrenamiento (Celsius -> Fahrenheit)
celsius = np.array([-40, -10,  0,  8, 15, 22,  38], dtype=float)
fahrenheit = np.array([-40,  14, 32, 46, 59, 72, 100], dtype=float)

# 2. DEFINIR EL MODELO
# Capa de entrada, una capa oculta con 1 neurona (capa intermedia) y salida
model = tf.keras.Sequential([
    tf.keras.layers.Dense(units=1, input_shape=[1]), # Capa oculta
    tf.keras.layers.Dense(units=1)                   # Capa de salida
])

# 3. COMPILAR Y ENTRENAR
model.compile(loss='mean_squared_error', optimizer=tf.keras.optimizers.Adam(0.1))

print("Comenzando entrenamiento (500 épocas)...")
history = model.fit(celsius, fahrenheit, epochs=1000, verbose=False)
print("¡Modelo entrenado!")

# Probar el modelo en Python antes de exportar
resultado = model.predict(np.array([100.0])) # type: ignore
print(f"Prueba rápida: 100°C son {resultado[0][0]}°F (Debería ser 212)")

# 4. GUARDAR MODELO EN FORMATO KERAS
keras_file = 'modelo_c_f.h5'
model.save(keras_file)
print(f"Modelo guardado como {keras_file}")

# 5. CONVERTIR A TENSORFLOW.JS
# Creamos una carpeta 'tfjs_target_dir' para guardar los archivos convertidos
output_dir = 'tfjs_target_dir'
os.makedirs(output_dir, exist_ok=True)

# Ejecutamos el comando de conversión desde el sistema
print("Convirtiendo modelo a formato Web usando subprocess...")

# Usamos sys.executable para asegurarnos de que se use el mismo entorno de Python
command = [
    sys.executable,
    "-m", "tensorflowjs.converters.converter",
    "--input_format=keras",
    keras_file,
    output_dir
]

result = subprocess.run(command, capture_output=True, text=True)
print(result.stdout)
print(result.stderr)

print(f"¡Listo! Copia la carpeta '{output_dir}' a tu proyecto web.")