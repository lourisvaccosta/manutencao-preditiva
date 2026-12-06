# Manutenção Preditiva com Python e Machine Learning

Modelo Random Forest que prevê falhas de máquinas a partir de temperatura, torque, rotação e desgaste de ferramenta, usando o dataset público **AI4I 2020 Predictive Maintenance**.

**Demo ao vivo:** https://lourisvaccosta.github.io/manutencao-preditiva/ (o modelo roda inteiro no navegador)

## Resultados (2.000 amostras de teste, limiar 0,306)

| Precisão | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 86,6% | 85,3% | 85,9% | 0,978 | 0,876 |

Foram detectadas 58 das 68 falhas, com 9 alarmes falsos em 1.932 leituras normais.

## Decisões de projeto

- **Sem vazamento de alvo:** as colunas `TWF, HDF, PWF, OSF, RNF` (tipos de falha) são descartadas.
- **Atributos físicos:** diferença de temperatura, potência (`torque × rpm × 2π/60`) e desgaste × torque.
- **Desbalanceamento (~3,4% de falhas):** `class_weight` e métricas de PR-AUC em vez de acurácia.
- **Limiar de decisão:** escolhido pelo F2, que privilegia recall, porque perder uma falha custa mais que um alarme falso.

## Como rodar

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python manutencao_preditiva.py data/ai4i2020.csv    # treina, avalia, gera resultados.png e modelo_manutencao.joblib
python exportar_modelo_json.py                      # exporta as árvores para JSON (usado no app web)
```

## Estrutura

```
manutencao_preditiva.py     treino, avaliação e função prever()
exportar_modelo_json.py     converte o Random Forest em JSON
modelo_manutencao.joblib    modelo treinado (scikit-learn 1.9)
data/ai4i2020.csv           dataset
docs/index.html             app web (GitHub Pages)
reports/                    carrossel para LinkedIn
```

## Limitações

O dataset é sintético. Para uso real, o caminho é treinar com dados históricos da planta, validar com a equipe de manutenção e fazer um piloto antes de confiar nos alertas.

O arquivo `.joblib` é um pickle: carregue apenas modelos de fontes confiáveis e com a mesma versão do scikit-learn.

## Dados e licença

Dataset: S. Matzka, *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository, licença CC BY 4.0. Código sob licença MIT (adicione o arquivo LICENSE).
