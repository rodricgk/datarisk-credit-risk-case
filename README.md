# Previsão de inadimplência por cobrança

Qual é a chance de uma cobrança ser paga com cinco dias ou mais de atraso? No [case público de Ciência de Dados Júnior da Datarisk](https://github.com/datarisk-io/datarisk-case-ds-junior), estimei essa probabilidade no momento da emissão. O desafio foi reconstruir o que já se sabia sobre cada cliente naquela data.

## Resultados e evidências

Escolhi o modelo `hgb_cfg2` porque ele teve o menor Brier na seleção. Na auditoria de março a junho de 2021, o modelo alcançou **AUC de 0,9311 e Brier de 0,0393** em 9.728 cobranças. A AUC mede a capacidade de ordenar as cobranças por risco. O Brier mede o erro quadrático médio das probabilidades previstas.

| Arquivo | O que consultar |
| --- | --- |
| [Relatório de métricas](reports/metrics.md) | Comparação dos modelos, avaliação por safra e segmento, calibração e incerteza |
| [Resultados em JSON](reports/metrics.json) | Métricas completas, intervalos por cliente, versões e hashes das bases |
| [Notebook de auditoria](notebooks/data_quality_audit.ipynb) | Verificações nas bases completas e execução da grade estendida |

Uma versão anterior chegou a uma AUC de 0,9403. Como também mudaram as cobranças avaliadas e as informações disponíveis para a previsão, a comparação não permite atribuir a diferença ao modelo.

## Problema e alvo

`INADIMPLENTE = 1` quando `DATA_PAGAMENTO - DATA_VENCIMENTO >= 5 dias`.

Um cliente pode receber várias cobranças no mesmo mês. Cada uma ocupa uma linha e recebe sua própria previsão. Para calcular os intervalos de confiança, mantive juntas as cobranças de cada cliente na reamostragem.

Uma equipe de cobrança poderia usar essas probabilidades para decidir com quem falar primeiro. O estudo não mediu o efeito desse contato nem o retorno financeiro da estratégia. Também não avaliou o uso do modelo para conceder crédito automaticamente.

## Protocolo temporal

A previsão ocorre na emissão, com os atributos da cobrança e o histórico comportamental mensal. Como as datas não incluem hora, o cálculo usa apenas eventos de datas anteriores ao corte.

| Etapa | Janela | Regra |
|---|---|---|
| Escolha da configuração | novembro/2020–fevereiro/2021 | Treino antes de 01/11/2020; comparar somente alvos conhecidos antes de 01/03/2021 |
| Auditoria da configuração escolhida | março–junho/2021 | Novo ajuste antes de 01/03/2021; avaliar todas as 9.728 cobranças, sem filtro por pagamento |
| Aplicação final | julho–novembro/2021 | Novo ajuste antes de 01/07/2021; preservar todas as 12.275 linhas e a ordem original |

A seleção de hiperparâmetros usou novembro a fevereiro. Março a junho já havia sido examinado em versões anteriores, de modo que a auditoria é retrospectiva. Um período novo é necessário para confirmar o resultado.

### O que pode ser conhecido no corte?

- Cobranças anteriores: somente emissões estritamente anteriores ao corte.
- Alvo binário: conhecido após pagamento antes do limiar, ou após vencimento + 5 dias sem pagamento anterior.
- Atraso final: conhecido somente após observar o pagamento.
- Contagem de cobranças: inclui pendentes; taxa de inadimplência usa como denominador apenas os rótulos já conhecidos.
- Valor médio: média dos valores não nulos, com a mesma função no treino e na aplicação.
- Histórico de cada linha do treino: congelado no início de sua safra.
- Histórico da seleção, auditoria e teste: congelado no início de cada bloco, sem incorporar pagamentos posteriores durante esse bloco.

Se ainda não dava para saber se uma cobrança atingiria cinco dias de atraso, ela ficava fora do treino. Apliquei a mesma regra à seleção, usando o início da auditoria como limite. Isso pode mudar o perfil das cobranças avaliadas. O relatório mostra quantas ficaram de fora.

### Cadastro e informação mensal

O cadastro é tratado como estático e a informação mensal como disponível na emissão. A base não informa versões cadastrais nem horários de ingestão para verificar essa hipótese. O controle temporal se aplica aos eventos de cobrança e pagamento.

## Como tratei os dados ausentes

Antes de cruzar as tabelas, o código confere as colunas, as chaves obrigatórias, a unicidade das dimensões, o formato da safra e os tipos das datas. Nos cruzamentos, a validação `many_to_one` evita que uma cobrança se multiplique por causa de cadastros repetidos.

- Um cliente sem cadastro recebe `DESCONHECIDO`. Isso o distingue de uma pessoa jurídica com cadastro e `FLAG_PF` vazio.
- Quando falta a linha mensal inteira, o código registra essa ausência separadamente dos campos de renda ou número de funcionários em branco.
- DDDs inválidos entram como desconhecidos.
- Para clientes sem histórico, as contagens começam em zero e as médias ficam em branco. Um indicador identifica a falta de histórico. A regra vale tanto no treino quanto na aplicação.
- Se o resultado da última safra ainda é desconhecido, ele continua em aberto.

### Datas suspeitas e população

A regra de qualidade sinalizou 71 cobranças de desenvolvimento com prazo negativo, prazo superior a 400 dias ou pagamento anterior à emissão registrada. Antecipação, renegociação ou reemissão podem explicar parte dos casos.

Por padrão, seus rótulos não entram no ajuste ou nos agregados de resultados. A existência da cobrança e seu valor continuam compondo o histórico quando observáveis. Nunca se filtra o CSV inteiro antes de construir os históricos.

A auditoria principal inclui todas as cobranças, inclusive suspeitas. O relatório mostra esse segmento separadamente e testa a sensibilidade de incluir esses rótulos no ajuste, mantendo fixa a população de auditoria. O teste não perde linhas.

Quando um indicador tem o mesmo valor em todo o treino, o modelo não aprende como reagir se esse valor mudar. Isso pode acontecer, por exemplo, quando um campo sempre preenchido começa a chegar em branco.

## Modelos e avaliação

Na grade padrão, comparei uma regressão logística sem balanceamento com três configurações de `HistGradientBoostingClassifier`. O menor Brier define a escolha e a AUC desempata. Desativei a parada antecipada com divisão aleatória dos dados.

O modo `--extended` compara também pesos balanceados e calibração isotônica. A configuração vencedora depende da grade avaliada.

Calibração usa os três meses completos anteriores ao corte de ajuste. O modelo-base e todo o pré-processamento são ajustados antes dessa janela e congelados com `FrozenEstimator`. Os rótulos de calibração devem estar maduros no corte externo. A mesma rotina é usada na seleção, auditoria e aplicação final; não há divisão temporal por posição de linhas.

São reportados AUC, Gini, KS com tratamento de empates, Average Precision, Brier e Log Loss. Brier Skill usa como referência a previsão constante igual à prevalência **da amostra avaliada**: é referência descritiva retrospectiva, não uma baseline operacional disponível antecipadamente.

A confiabilidade das probabilidades é examinada por faixas de score, safra e presença de histórico. Brier combina aspectos de discriminação e calibração; sua variação sozinha não comprova mudança de calibração.

Para os intervalos de confiança, usei 300 reamostragens por cliente com a semente 42. Todas contribuem para o Brier. A AUC exige que a amostra tenha as duas classes. Como o modelo fica fixo, os intervalos não capturam a incerteza de escolher ou treinar outro modelo, nem de aplicá-lo em um período com comportamento diferente.

## Como reproduzir

Python **3.11 ou superior**; execução validada com Python 3.14. Dependências fixadas em [requirements.txt](requirements.txt).

1. Instale: `pip install -r requirements.txt`.
2. Baixe os quatro CSVs da pasta [data do case oficial](https://github.com/datarisk-io/datarisk-case-ds-junior/tree/master/data). Não são republicados neste repositório.
3. Execute:

```bash
python -m unittest discover -s tests -v
python solution.py --data-dir /caminho/das/bases
# Reproduz a grade completa usada no notebook e no relatório publicado:
python solution.py --extended --data-dir /caminho/das/bases
```

Arquivos esperados: `base_cadastral.csv`, `base_info.csv`, `base_pagamentos_desenvolvimento.csv` e `base_pagamentos_teste.csv`.

O comando gera `submissao_case.csv`, `reports/metrics.json` e `reports/metrics.md`.
Use `--output` e `--report-dir` para manter execuções separadas. Rodar a grade padrão substitui o relatório pela execução padrão; o campo `extended` registra qual grade foi usada.

Para executar o notebook ou reconstruí-lo, defina `DATARISK_DATA_DIR` no ambiente e execute `python scripts/build_audit_notebook.py`. Esse comando recria o notebook a partir do script e executa todas as células. Não é necessário rodar o CLI antes dele.

## Testes e limitações restantes

Os testes verificam o limite de cinco dias e se os pagamentos futuros alteram previsões passadas. Também cobrem eventos na data de corte, disponibilidade dos rótulos, consistência entre treino e aplicação, histórico incompleto, cadastro ausente, ordem das linhas, população avaliada e isolamento da calibração.

Limitações da avaliação:

- disponibilidade histórica real de cadastro e informação mensal;
- confiabilidade e cobertura dos desfechos fornecidos pelo case;
- auditoria retrospectiva em um período já examinado;
- grupos pequenos e mudanças de distribuição;
- diferença entre um snapshot fixo e uma operação que atualiza o histórico mensalmente.

A próxima validação precisa de um período novo, datas de disponibilidade registradas e critérios de negócio definidos de antemão.

## Fonte e contexto

Projeto independente de portfólio baseado no [case oficial](https://github.com/datarisk-io/datarisk-case-ds-junior). A Datarisk não participou da implementação e não endossa a solução. Bases e submissão não são versionadas.

