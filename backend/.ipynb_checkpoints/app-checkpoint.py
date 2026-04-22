from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app) # Crucial para conectar con Astro sin errores de permisos

# 1. Función de Transformación (REQUISITO PARA EL .PKL)

# Definimos la función antes de cargar el modelo porque joblib guarda la referencia
def crear_features(X):
    X = X.copy()
    
    # Términos Cuadráticos
    X['actividad2'] = X['actividad'] ** 2
    X['sueno2'] = X['sueno'] ** 2
    X['estres2'] = X['estres'] ** 2
    
    # Interacciones
    X['act_x_sueno'] = X['actividad'] * X['sueno']
    X['act_x_estres'] = X['actividad'] * X['estres']
    X['sueno_x_estres'] = X['sueno'] * X['estres']
    
    return X

# 2. Carga del Modelo

try:
    # Usamos el nombre del archivo generado en el paso anterior
    modelo_pipeline = joblib.load("modelo_bienestar.pkl")
    print("Modelo cargado exitosamente.")
except Exception as e:
    print(f"Error al cargar el modelo: {e}")

# 3. Lógica de Categorización (Sincronizada con escala -87 a 270)

def obtener_metadatos_bienestar(puntaje):
    if puntaje > 180:
        return {
            "perfil": "Bienestar Óptimo",
            "css": "bg-green-600 text-white",
            "color": "#00C853",
            "consejo": "¡Nivel Pro! Tu resiliencia fisiológica es máxima."
        }
    elif 60 < puntaje <= 180:
        return {
            "perfil": "Estado Saludable",
            "css": "bg-green-100 text-green-800",
            "color": "#B2FF59",
            "consejo": "Muy buen trabajo. Mantienes un balance favorable."
        }
    elif -10 < puntaje <= 60:
        return {
            "perfil": "Equilibrio Neutro",
            "css": "bg-blue-100 text-blue-800",
            "color": "#00B0FF",
            "consejo": "Zona de transición. Evita variaciones negativas en tu descanso."
        }
    elif -50 <= puntaje <= -10:
        return {
            "perfil": "Riesgo Moderado",
            "css": "bg-yellow-100 text-yellow-800",
            "color": "#FF9100",
            "consejo": "Atención: El impacto del estrés está erosionando tu recuperación."
        }
    else:
        return {
            "perfil": "Agotamiento Crítico",
            "css": "bg-red-100 text-red-800",
            "color": "#D50000",
            "consejo": "Alerta de Burnout: Necesitas intervención inmediata."
        }

# 4. Rutas de la API

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "online",
        "proyecto": "Analisis de Bienestar",
        "mensaje": "Apy funcionando corectamente"
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Validación de datos
        required = ["actividad", "sueno", "estres"]
        if not data or not all(k in data for k in required):
            return jsonify({"error": f"Faltan variables: {required}"}), 400

        # Conversión a números
        input_data = {
            "actividad": float(data["actividad"]),
            "sueno": float(data["sueno"]),
            "estres": float(data["estres"])
        }

        # El Pipeline se encarga de llamar a 'crear_features_avanzadas' internamente
        df_input = pd.DataFrame([input_data])
        puntaje_predicho = modelo_pipeline.predict(df_input)[0]

        # Obtener metadatos
        meta = obtener_metadatos_bienestar(puntaje_predicho)

        return jsonify({
            "status": "success",
            "data": {
                "puntaje": round(float(puntaje_predicho), 2),
                "perfil": meta["perfil"],
                "consejo": meta["consejo"],
                "ui": {
                    "clase_tailwind": meta["css"],
                    "color_hex": meta["color"]
                }
            },
            "inputs": input_data
        })

    except Exception as e:
        return jsonify({"error": "Error procesando la solicitud", "detalle": str(e)}), 500

if __name__ == "__main__":
    # Ejecutar en el puerto 5001
    app.run(debug=True, port=5001, use_reloader=False)