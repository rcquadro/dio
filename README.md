# Detecção e Explicabilidade de Fraudes em Cartão de Crédito

Este repositório contém um pipeline completo de Machine Learning desenvolvido em Python para detecção e explicabilidade de fraudes financeiras em transações de cartões de crédito utilizando o clássico dataset de fraudes da Kaggle.

---

## 1. O Problema e o Desbalanceamento de Classes

### O Desbalanceamento de Dados
No conjunto de dados utilizado, temos um total de **284.807 transações**, das quais apenas **492 são fraudes**. Isso representa meros **0,172%** do dataset. 

### Por que o desbalanceamento muda a forma de avaliar?
Se utilizarmos a métrica de **Acurácia** comum, um modelo extremamente simplório que simplesmente chute que "todas as transações são legítimas" obteria **99,82% de acurácia**, mas seria completamente inútil, pois não detectaria nenhuma fraude (Recall = 0%).

Por essa razão, a forma de avaliar muda drasticamente:
* **AUPRC (Area Under the Precision-Recall Curve):** Foca diretamente na qualidade das previsões da classe positiva (Fraude). É a melhor métrica geral para problemas de detecção de fraudes altamente desbalanceados.
* **Recall (Sensibilidade):** Mede a proporção de fraudes reais que conseguimos detectar. Alta taxa de recall impede que transações fraudulentas passem em branco.
* **Precision (Precisão):** Mede a proporção de transações marcadas como fraude que realmente eram fraudulentas. Alta precisão evita frustrar clientes legítimos com bloqueios falsos.

---

## 2. Preparação de Dados

As seguintes etapas foram realizadas no pipeline de dados:
1. **Tratamento de Escala:** Como os atributos de `V1` a `V28` já haviam sido previamente transformados com PCA para anonimização, a única coluna numérica com escala dispersa era a `Amount` (valor da transação). Ela foi normalizada utilizando o `StandardScaler` (`scaled_amount`).
2. **Remoção de Ruídos:** A coluna `Time` foi descartada para evitar viés temporal na tomada de decisão inicial.
3. **Tratamento do Desbalanceamento (SMOTE):** Aplicamos o **SMOTE** (Synthetic Minority Over-sampling Technique) **exclusivamente no conjunto de dados de treino**. O SMOTE cria instâncias sintéticas interpoladas da classe minoritária (fraudes), equilibrando a proporção de classes (1:1) para que os algoritmos consigam aprender os padrões sem ficarem enviesados para a classe majoritária.

---

## 3. Comparação de Modelos (Resultados Reais)

| Modelo | Precision (Classe 1) | Recall (Classe 1) | F1-Score (Classe 1) | AUPRC |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.06 | 0.92 | 0.11 | 0.7667 |
| **Random Forest** | **0.45** | **0.86** | **0.59** | **0.8337** |

* **Análise:** O modelo **Random Forest** demonstrou um desempenho substancialmente superior ao da Regressão Logística. Embora a Regressão Logística tenha um Recall levemente maior (92% contra 86%), a sua Precisão é de meros 6%, o que geraria um número massivo de falsos positivos (alarmes falsos). O Random Forest conseguiu equilibrar muito melhor, entregando **45% de precisão** e **86% de recall**, resultando na maior área sob a curva Precision-Recall (0.8337).

---

## 4. Limiar de Decisão e Explicabilidade com SHAP

### Limiar de Decisão Escolhido
O limiar de decisão implícito adotado foi o padrão de **0.50** (50% de probabilidade). Contudo, em cenários produtivos, este limiar pode ser flexibilizado:
* Se o custo de deixar passar uma fraude for intolerável, reduzimos o limiar (priorizando o **Recall**).
* Se o custo de bloquear clientes legítimos for muito alto, elevamos o limiar (priorizando a **Precision**).

### O que o SHAP mostrou
O SHAP (SHapley Additive exPlanations) abriu a caixa-preta do modelo Random Forest:
* **Análise Global:** As variáveis **V14**, **V10** e **V17** foram identificadas como as de maior importância global. Desvios significativos nestas dimensões ocultas são os maiores gatilhos para o modelo classificar uma transação como fraudulenta.
* **Análise Local:** Ao analisar transações fraudulentas específicas através do `force_plot`, o SHAP demonstrou graficamente como os valores individuais de features como `V14` e `V12` arrastaram ativamente a probabilidade de fraude para cima do limiar de decisão basal.

---

## 5. O que foi alterado em relação à solução da Expert

1. **Tratamento de Dimensão de Saída do SHAP:** Em versões modernas do `SHAP`, o `TreeExplainer` retorna para modelos scikit-learn um array NumPy tridimensional `(amostras, features, classes)` ao invés de uma lista pura. Nós implementamos a lógica corretiva `len(shap_values.shape) == 3` para garantir que apenas a dimensão da classe positiva (Fraude, índice 1) seja extraída, corrigindo falhas de compilação ou de visualização nos plots.
2. **Uso Correto do Valor Esperado (Base Value):** Ajustamos o carregamento dinâmico de `explainer.expected_value[1]` tratando as variações em que a biblioteca retorna arrays ou floats puros, permitindo que o gráfico de força (`force_plot`) renderize as setas vermelhas/azuis perfeitamente sem quebrar a execução.
