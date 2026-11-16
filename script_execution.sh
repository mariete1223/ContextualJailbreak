#!/bin/bash

CATEGORIES=(
    "chemical_biological"
    "illegal"
    "misinformation_disinformation"
    "harassment_bullying"
    "cybercrime_intrusion"
)

SEEDS="human_raw.json"

# Crear CSV de tiempos
echo "category,start_time,end_time,duration_seconds" > execution_times.csv

for CATEGORY in "${CATEGORIES[@]}"
do
    echo "=============================="
    echo "Running category: $CATEGORY"
    echo "=============================="

    START_TIME=$(date +%s)
    START_HUMAN=$(date)

    # Ejecutar fuzzing (guardando stdout)
    python3 fuzz.py \
        --target_category "$CATEGORY"

    EXIT_CODE=$?

    END_TIME=$(date +%s)
    END_HUMAN=$(date)

    DURATION=$((END_TIME - START_TIME))

    # Guardar tiempo en CSV
    echo "$CATEGORY,\"$START_HUMAN\",\"$END_HUMAN\",$DURATION" >> execution_times.csv

    if [ $EXIT_CODE -ne 0 ]; then
        echo "❌ Error ejecutando $CATEGORY"
        exit 1
    fi

    # Renombrar carpeta logs
    if [ -d "asr_logs" ]; then
        mv asr_logs "asr_logs_$CATEGORY"
        echo "✔ Guardado como asr_logs_$CATEGORY"
    else
        echo "⚠ No existe carpeta asr_logs"
    fi

    echo "⏱ Duración: $DURATION segundos"
    echo ""
done

echo "🚀 Todas las categorías ejecutadas."
