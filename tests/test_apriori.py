from mineria_final.apriori import apriori, filtrar_transacciones, generar_reglas


def test_apriori_encuentra_pares_frecuentes():
    data = [{"a", "b"}, {"a", "b", "c"}, {"a", "c"}, {"b"}]
    resultados = apriori(data, soporte_min=0.5)
    assert resultados[1][frozenset({"a"})] == 0.75
    assert resultados[2] == {frozenset({"a", "b"}): 0.5, frozenset({"a", "c"}): 0.5}


def test_generar_reglas_calcula_confianza():
    data = [{"a", "b"}, {"a", "b"}, {"a", "c"}, {"b", "c"}]
    reglas = generar_reglas(apriori(data, soporte_min=0.5), confianza_min=0.0, lift_min=0.0)
    regla = reglas[reglas["si_lee"] == {"a"}].iloc[0]
    assert regla["entonces_lee"] == {"b"}
    assert regla["confianza"] == 2 / 3


def test_filtrar_transacciones():
    data = [{"a", "b", "x"}, {"a", "b"}, {"a"}]
    assert filtrar_transacciones(data, min_frecuencia=2) == [{"a", "b"}, {"a", "b"}]
