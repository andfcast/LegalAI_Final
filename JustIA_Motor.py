import os
import sys
import torch
from transformers import pipeline
from sklearn.metrics import classification_report

def inicializar_motor_ia():
    """
    Inicializa el pipeline de clasificación semántica avanzado.
    Utiliza un modelo BERT optimizado para el idioma español (XNLI).
    """
    print("=" * 70)
    print(" SISTEMA JustIA - CORPORACIÓN UNIVERSITARIA DE ASTURIAS ")
    print("=" * 70)
    print("Cargando componentes neuronales de Deep Learning...")
    
    try:
        # Desactivar advertencias de paralelismo de tokenizers para una salida limpia
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        # Inicializar el clasificador Zero-Shot en español
        clasificador = pipeline(
            "zero-shot-classification",
            model="Recognai/bert-base-spanish-wwm-cased-xnli"
        )
        print("Modelo JustIA-BERT cargado correctamente en memoria.\n")
        return clasificador
    except Exception as e:
        print(f"ERROR: No se pudieron cargar los modelos de IA: {e}")
        sys.exit(1)
        
def ejecutar_auditoria_global(motor_nlp):
    """
    Evalúa el modelo frente a un grupo de control calificado 
    por docentes (verdades de terreno) y genera las métricas globales del sistema.
    """
    print("=" * 75)
    print("              MÓDULO DE AUDITORÍA Y MÉTRICAS GLOBALES (JustIA)            ")
    print("=" * 75)
    print("Procesando lote de prueba verificado por docentes...")

    # 1. Datos de prueba con su etiqueta real (Verdad de Terreno / Ground Truth)
    casos_prueba = [
        {"texto": "No me pagan las horas extras de este mes en el taller.", "real": "Laboral"},
        {"texto": "Mi esposo me golpeó y me echó de la casa sin mis hijos.", "real": "Familia"},
        {"texto": "Queremos recuperar el predio del que nos desplazó la violencia.", "real": "Civil/Tierras"},
        {"texto": "Me estafaron con un contrato falso de compraventa de un carro.", "real": "Civil/Tierras"},
        {"texto": "Fui amenazado por un grupo al margen de la ley en mi comunidad.", "real": "Penal/Víctimas"}
    ]
    
    mapeo_categorias = {
        "Derecho de Familia y Violencia de Género": "Familia",
        "Derecho Laboral y Prestaciones Sociales": "Laboral",
        "Derecho Civil, Tierras y Restitución": "Civil/Tierras",
        "Derecho Penal y Víctimas del Conflicto Armado": "Penal/Víctimas"
    }

    etiquetas_reales = []
    etiquetas_predichas = []
    categorias_justia = list(mapeo_categorias.keys())

    # 2. El modelo predice cada caso del lote de prueba
    for caso in casos_prueba:
        resultado = motor_nlp(
            caso["texto"],
            candidate_labels=categorias_justia,
            hypothesis_template="Este texto jurídico trata sobre {}."
        )
        larga_predicha = resultado['labels'][0]
        corta_predicha = mapeo_categorias[larga_predicha]

        etiquetas_reales.append(caso["real"])
        etiquetas_predichas.append(corta_predicha)

    # 3. Cálculo matemático de métricas con Scikit-Learn
    reporte = classification_report(
        etiquetas_reales, 
        etiquetas_predichas, 
        labels=["Familia", "Laboral", "Civil/Tierras", "Penal/Víctimas"],
        zero_division=0
    )
    
    print("\nREPORTES DE RENDIMIENTO DEL SISTEMA:")
    print(reporte)
    print("-" * 75)
    print("¿CÓMO INTERPRETAR ESTAS MÉTRICAS EN DERECHO?")
    print(" * Precision (Precisión): De todo lo que la IA marcó como 'Familia', ¿cuánto lo era?")
    print(" * Recall (Exhaustividad): De todos los casos reales de 'Familia', ¿cuántos logró detectar?")
    print(" * F1-Score: El balance ideal. Si está por encima del 70%, el modelo es viable para diagnóstico.")
    print("=" * 75 + "\n")

def asistir_caso_justia(motor_nlp, consulta_usuario):
    """
    Procesa la consulta del usuario, calcula la afinidad semántica y
    despliega la trazabilidad.
    """
    # Se definen las categorías según el Marco Colombiano
    categorias = [
        "Derecho de Familia y Violencia de Género",
        "Derecho Laboral y Prestaciones Sociales",
        "Derecho Civil, Tierras y Restitución",
        "Derecho Penal y Víctimas del Conflicto Armado"
    ]
    
    # Se ejecuta el motor de NLP
    resultado = motor_nlp(
        consulta_usuario,
        candidate_labels=categorias,
        hypothesis_template="Este texto jurídico trata sobre {}."
    )
    
    # Se crean métricas para la trazabilidad y auditoría
    categoria_sugerida = resultado['labels'][0]
    certeza = resultado['scores'][0] * 100
    confianza = list(zip(resultado['labels'], resultado['scores']))
    
    # 4. SALIDA
    print("=" * 70)
    print("                 SISTEMA DE ASISTENCIA VIRTUAL JustIA                 ")
    print("======================================================================")
    print(f"TEXTO INGRESADO:\n\"{consulta_usuario}\"\n")
    print(f"--> CLASIFICACIÓN SUGERIDA :  【 {categoria_sugerida.upper()} 】")
    print(f"--> CONFIANZA DEL ALGORITMO:  {certeza:.2f}%")
    print("-" * 70)
    print("TRAZABILIDAD Y PESOS MATEMÁTICOS (Mecanismo de Auditoría):")
    print("El estudiante puede evaluar el margen de error comparando los pesos:")
    
    # Se resalta la opción elegida
    for i, (cat, score) in enumerate(confianza, start=1):        
        marcador = "[X]" if i == 1 else "[ ]"
        print(f"  {marcador} Opción {i}: {cat:<48} -> Probabilidad: {score*100:.2f}%")
        
    print("-" * 70)
    print("ADVERTENCIA:")
    print(" > 1. Este módulo actúa estrictamente como una herramienta didáctica.")    
    print(" > 2. El estudiante DEBE verificar la jurisprudencia de las altas cortes")
    print("      colombianas antes de proceder con el agendamiento definitivo.")
    print("=" * 70 + "\n")


# ======================================================================
# SIMULACIÓN CON EL MOTOR DE IA
# ======================================================================
if __name__ == "__main__":
    # Inicializar el motor una sola vez para optimizar recursos
    justia_engine = inicializar_motor_ia()
    
    ejecutar_auditoria_global(justia_engine)
        
    caso_prueba_1 = (
        "Mi pareja controla todo el dinero que entra a la casa, me quitó las escrituras "
        "de la propiedad rural y me amenaza con dejarme en la calle con mis hijos si lo denuncio."
    )
    asistir_caso_justia(justia_engine, caso_prueba_1)
        
    caso_prueba_2 = (
        "Hace unos años tuvimos que salir corriendo de nuestra vereda por la llegada de "
        "hombres armados que nos quitaron todo. Necesito saber cómo declarar esto ante la UARIV."
    )
    asistir_caso_justia(justia_engine, caso_prueba_2)
    
    caso_prueba_3 = (
        "Mi jefe no me pagó la prima legal ni las cesantías al terminar el contrato."
    )
    
    asistir_caso_justia(justia_engine, caso_prueba_3)