"""Implementación propia del algoritmo Apriori y de las reglas de asociación."""

from collections import Counter
from itertools import combinations

import pandas as pd


def filtrar_transacciones(transacciones, min_frecuencia) -> list[set]:
    """Quita los ítems que aparecen menos de min_frecuencia veces y las canastas
    que quedan con menos de 2 ítems."""
    conteo = Counter()
    for t in transacciones:
        conteo.update(t)
    frecuentes = {item for item, n in conteo.items() if n >= min_frecuencia}
    filtradas = [t & frecuentes for t in transacciones]
    return [t for t in filtradas if len(t) >= 2]


def obtener_items_unicos(data):
    items = set()
    for transaccion in data:
        for item in transaccion:
            items.add(frozenset([item]))
    return items


def calcular_soporte(candidato, data):
    contador = 0
    for transaccion in data:
        if candidato.issubset(transaccion):
            contador += 1
    return contador / len(data)


def filtrar_por_soporte(candidatos, data, soporte_min):
    frecuentes = {}
    for candidato in candidatos:
        sop = calcular_soporte(candidato, data)
        if sop >= soporte_min:
            frecuentes[candidato] = sop
    return frecuentes


def generar_candidatos(itemsets_frecuentes, k):
    itemsets = list(itemsets_frecuentes)
    candidatos = set()
    for i in range(len(itemsets)):
        for j in range(i + 1, len(itemsets)):
            union = itemsets[i] | itemsets[j]
            if len(union) == k:
                candidatos.add(union)
    return candidatos


def apriori(data, soporte_min):
    """Algoritmo Apriori completo: devuelve todos los itemsets frecuentes por nivel
    como {k: {itemset: soporte}}."""
    resultados = {}

    # Paso 1: itemsets de tamaño 1
    candidatos_1 = obtener_items_unicos(data)
    frecuentes_1 = filtrar_por_soporte(candidatos_1, data, soporte_min)
    resultados[1] = frecuentes_1

    k = 2
    itemsets_actuales = frecuentes_1

    # Iterar generando candidatos de tamaño creciente
    while itemsets_actuales:
        candidatos_k = generar_candidatos(itemsets_actuales, k)
        frecuentes_k = filtrar_por_soporte(candidatos_k, data, soporte_min)
        if not frecuentes_k:
            break
        resultados[k] = frecuentes_k
        itemsets_actuales = frecuentes_k
        k += 1

    return resultados


def mostrar_resultados(resultados):
    for k, itemsets in resultados.items():
        print(f"\n--- Itemsets frecuentes de tamaño {k} ---")
        for itemset, sop in itemsets.items():
            print(f"{set(itemset)} -> soporte = {sop:.3f}")


def generar_reglas(resultados, confianza_min=0.3, lift_min=1.0) -> pd.DataFrame:
    soporte = {i: s for nivel in resultados.values() for i, s in nivel.items()}
    reglas = []
    for k, itemsets in resultados.items():
        if k < 2:
            continue
        for itemset, sop in itemsets.items():
            for r in range(1, k):
                for A in combinations(itemset, r):
                    A = frozenset(A)
                    B = itemset - A
                    conf = sop / soporte[A]
                    lift = conf / soporte[B]
                    if conf >= confianza_min and lift >= lift_min:
                        reglas.append((set(A), set(B), sop, conf, lift))
    return pd.DataFrame(
        reglas, columns=["si_lee", "entonces_lee", "soporte", "confianza", "lift"]
    ).sort_values("lift", ascending=False)
