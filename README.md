
# Pipeline MLOps no AWS SageMaker com SOLID e Configurações Prontas para Produção

## 1. Objetivo

<p align="justify">Desenvolvimento de um pipeline de aprendizado de máquina robusto para o conjunto de dados do Titanic, utilizando princípios de Programação Orientada a Objetos (OOP), SOLID e padrões de projeto profissionais, implementados por meio do SDK Python do AWS SageMaker. O projeto também incorpora gerenciamento centralizado e rigoroso de configurações com Pydantic e YAML, seguindo boas práticas de engenharia de software e ciência de dados orientadas à produção.</p>

## 2. Padrões Arquiteturais e de Projeto

<p align="justify">O projeto é modularizado em componentes distintos para garantir responsabilidade única, manutenibilidade, reutilização de código e separação de preocupações. A arquitetura segue princípios de Programação Orientada a Objetos (OOP) e SOLID, organizando as etapas de processamento, treinamento, inferência e orquestração em módulos independentes.</p>

<p align="justify">1. <strong>Config Management Pattern (<code>src/config_loader.py</code>):</strong> Centraliza parâmetros, caminhos de dados e hiperparâmetros em arquivos YAML estruturados (<code>config/config.yaml</code> e <code>config.yaml</code>), aplicando validação estrita e tipagem em tempo de execução via Pydantic (<em>Fail Fast</em>).</p>

<p align="justify">2. <strong>Transform Pattern (<code>src/preprocessing.py</code>):</strong> Isola a engenharia de atributos, a imputação de valores ausentes e a preparação dos dados em uma classe transformadora reutilizável, garantindo consistência entre as etapas de treinamento e inferência.</p>

<p align="justify">3. <strong>Reproducible Model Pattern (<code>src/train.py</code>):</strong> Encapsula o treinamento do modelo scikit-learn (<code>scikit-learn==1.2.1</code>) com sementes aleatórias fixas e hiperparâmetros obtidos diretamente do arquivo de configuração, favorecendo resultados determinísticos e compatíveis com o runtime do SageMaker.</p>

<p align="justify">4. <strong>Inference & Feature Alignment Pattern (<code>src/inference.py</code> e <code>inference.py</code>):</strong> Implementa <code>model_fn</code>, <code>input_fn</code>, <code>predict_fn</code> e <code>output_fn</code> com suporte a <code>application/json</code> e <code>text/csv</code> (incluindo CSV sem cabeçalho), alinhando nomes e ordem de colunas ao <code>feature_names_in_</code> do modelo para evitar erros de validação no container.</p>

<p align="justify">5. <strong>Workflow Pipeline & Deployment (<code>orchestrator.py</code> e <code>deploy_endpoint.py</code>):</strong> Orquestra a execução de ponta a ponta, empacotando artefatos (<code>model.joblib</code> e <code>inference.py</code>), enviando ao Amazon S3 e implantando o endpoint <code>titanic-endpoint-v3</code> no AWS SageMaker.</p>

## 3. Estrutura Completa do Projeto

<p align="justify">A estrutura de diretórios reflete o estado atual do repositório, separando configurações, scripts de orquestração, módulos em <code>src/</code>, artefatos e limpeza na AWS. Essa organização facilita a manutenção, os testes individuais e a evolução independente dos componentes.</p>

```text
Titanic Final/
├── Titanic/                 # Subdiretório auxiliar / legado do projeto
├── artifacts/               # Artefatos locais (model.joblib, model.tar.gz)
├── config/
│   └── config.yaml          # Parâmetros complementares de configuração
├── data/                    # Base de dados bruta e derivados do Titanic
├── src/
│   ├── __init__.py
│   ├── config_loader.py     # Carregamento e validação de configurações (Pydantic)
│   ├── preprocessing.py     # Limpeza, imputação e transformação dos dados
│   ├── train.py             # Treinamento do modelo (scikit-learn==1.2.1)
│   ├── inference.py         # Inferência JSON/CSV e alinhamento de features
│   ├── setup_role.py        # Configuração de IAM role e políticas de acesso
│   └── test_endpoint.py     # Validação de inferência no endpoint SageMaker
├── cleanup_aws.py           # Limpeza complementar de recursos na AWS
├── deploy_endpoint.py       # Implantação do modelo no SageMaker (titanic-endpoint-v3)
├── inference.py             # Cópia/entrypoint de referência na raiz do projeto
├── Makefile                 # Automação de comandos (install, deploy, test-api, destroy, clean)
├── orchestrator.py          # Orquestração principal do pipeline
├── requirements.txt         # Dependências Python do projeto
├── config.yaml              # Configuração principal (AWS, S3, endpoint, payload de teste)
└── README.md                # Documentação do projeto
```

## 4. Comandos Rápidos de Automação (Makefile)

<p align="justify">O projeto utiliza um <code>Makefile</code> como orquestrador das principais operações, simplificando a preparação do ambiente, a autenticação na AWS, a implantação, os testes de inferência e a remoção de recursos.</p>

| Comando | Descrição |
| --- | --- |
| `aws configure` | Configura credenciais (Access Key, Secret Key), região padrão (`us-east-1`) e formato de saída da AWS CLI. |
| `make install` | Cria o ambiente virtual Python (`.venv`) e instala as dependências definidas em `requirements.txt`. |
| `make setup-role` | Verifica e atualiza o IAM execution role e suas permissões para o SageMaker. |
| `make run-pipeline` | Executa o pipeline de preparação, treinamento e geração de artefatos do modelo. |
| `make deploy-endpoint` | Empacota/valida artefatos e implanta o endpoint `titanic-endpoint-v3` no AWS SageMaker. |
| `make test-api` | Executa `src/test_endpoint.py` enviando payload `text/csv` e exibe o JSON de resposta (ex.: `{"prediction": [0]}`). |
| `make destroy` | Remove endpoint, configuração de endpoint e modelo provisionados na AWS para interromper cobranças. |
| `make clean` | Executa a limpeza dos recursos na AWS e remove arquivos temporários, artefatos locais ou `.venv` conforme o alvo. |

## 5. Guia Passo a Passo de Instalação e Execução

### 5.1. Pré-requisitos

<p align="justify">Antes de iniciar a execução, é necessário possuir um ambiente Ubuntu Linux com Python 3.11 (e ambiente isolado para treino em <code>scikit-learn==1.2.1</code> quando aplicável), uma conta ativa na AWS com permissões para SageMaker, S3 e IAM, além da AWS CLI instalada e autenticada.</p>

```bash
aws configure
python3.11 -m venv .venv
```

### 5.2. Instalação do Ambiente e Dependências

## Configuração Obrigatória da Conta AWS

<p align="justify">Este projeto <strong>não</strong> é zero-config para terceiros: nomes de buckets S3 são globalmente únicos e o bucket utilizado durante o desenvolvimento pertence a outra conta. Antes de rodar o pipeline em outra conta, ajuste os parâmetros abaixo:</p>

- **Credenciais e região:** autentique na conta de destino com `aws configure` (ou SSO/variáveis de ambiente) e confira a região em `config.yaml`.
- **Bucket S3 próprio:** crie um bucket na sua conta/região e atualize o nome do bucket em `config.yaml` (e em qualquer referência de upload/deploy).
- **IAM Execution Role:** garanta um papel de execução do SageMaker na sua conta via `make setup-role` ou configurando o ARN correspondente.
- **Nome do endpoint:** ajuste o nome do endpoint em `config.yaml` se quiser evitar conflitos com recursos existentes.
- **Compatibilidade do artefato:** caso `artifacts/` não esteja versionado ou tenha sido treinado em outra versão, gere o pacote compatível com o runtime do container (`scikit-learn==1.2.1`) antes do deploy.

<p align="justify">Execute o comando abaixo para criar o ambiente virtual Python e instalar automaticamente todas as dependências necessárias ao funcionamento do projeto.</p>

<p align="justify">Execute o comando abaixo para criar o ambiente virtual Python e instalar automaticamente todas as dependências necessárias ao funcionamento do projeto.</p>

```bash
make install
```

### 5.3. Execução do Pipeline MLOps

<p align="justify">Para executar o fluxo completo de processamento e treinamento, utilize o comando abaixo. A orquestração integra as etapas de preparação dos dados, treinamento reprodutível e geração dos artefatos de modelo.</p>

```bash
make run-pipeline
```

### 5.4. Configuração de Permissões na AWS

<p align="justify">Quando necessário, execute o comando abaixo para configurar o papel de execução e as permissões utilizadas pelo projeto na AWS.</p>

```bash
make setup-role
```

### 5.5. Implantação do Modelo

<p align="justify">Após a conclusão do treinamento e do upload do pacote (<code>model.joblib</code> e <code>inference.py</code>) para o S3, execute o comando de implantação para provisionar o endpoint <code>titanic-endpoint-v3</code>.</p>

```bash
make deploy-endpoint
```

### 5.6. Teste da API de Inferência

<p align="justify">Após a conclusão da implantação, execute o comando abaixo para enviar dados de teste em <code>text/csv</code> ao endpoint e verificar o funcionamento da inferência em tempo real.</p>

```bash
make test-api
```

### 5.7. Limpeza dos Recursos na AWS

<p align="justify">Ao finalizar os testes, execute o comando de destruição para remover os recursos provisionados na nuvem, evitando cobranças desnecessárias pela manutenção de endpoints e outros componentes ativos.</p>

```bash
make destroy
```

<p align="justify">O comando <code>make clean</code> também pode ser utilizado quando houver necessidade de executar a limpeza dos recursos na AWS e remover artefatos locais ou o ambiente virtual Python.</p>

```bash
make clean
```

## 6. Boas Práticas de Configuração e Engenharia

### 6.1. Separação de Responsabilidades

<p align="justify">Nenhum caminho de arquivo, região da AWS, nome de bucket ou hiperparâmetro precisa ficar definido diretamente nos scripts Python. Os parâmetros operacionais são centralizados no arquivo YAML, reduzindo o acoplamento e facilitando a manutenção.</p>

### 6.2. Validação Antecipada

<p align="justify">O módulo de carregamento de configurações utiliza Pydantic para validar a estrutura e os tipos dos parâmetros antes da execução das operações na nuvem. Dessa maneira, inconsistências podem ser identificadas antes da alocação de instâncias e da criação de recursos potencialmente geradores de custos.</p>

### 6.3. Reprodutibilidade do Treinamento

<p align="justify">A utilização de sementes aleatórias fixas, hiperparâmetros centralizados e dependências declaradas contribui para a reprodução dos experimentos e para a consistência dos resultados obtidos durante o treinamento do modelo.</p>

### 6.4. Engenharia de Atributos Reutilizável

<p align="justify">O isolamento das operações de limpeza, imputação de valores ausentes e transformação dos dados em uma classe específica permite reutilizar a mesma lógica de preparação, reduzindo divergências entre os dados utilizados no treinamento e aqueles recebidos durante a inferência.</p>

### 6.5. Compatibilidade de Runtime e Alinhamento de Features

<p align="justify">Manter o artefato serializado alinhado à versão do container de inferência (<code>scikit-learn==1.2.1</code>) e normalizar entradas <code>text/csv</code> no <code>inference.py</code> evita erros de desserialização e falhas de <code>feature_names_in_</code> em produção.</p>

### 6.6. Versionamento e Rastreabilidade

<p align="justify">O versionamento do código no GitHub e a padronização de artefatos no S3 mantêm o histórico das alterações de infraestrutura, scripts de inferência e configurações.</p>

### 6.7. Segurança e Controle de Custos

<p align="justify">A automatização do gerenciamento de permissões e da exclusão dos recursos provisionados contribui para uma operação mais segura e controlada. A remoção dos endpoints após os testes reduz o risco de cobranças decorrentes de recursos computacionais mantidos sem necessidade.</p>

## 7. Considerações Finais

<p align="justify">O projeto demonstra a aplicação de práticas de engenharia de software ao desenvolvimento e à implantação de modelos de aprendizado de máquina na AWS. A combinação de arquitetura modular, princípios SOLID, validação de configurações com Pydantic, arquivos YAML e automação com Makefile proporciona uma estrutura organizada, reproduzível e preparada para evoluir em direção a ambientes de produção.</p>

<p align="justify">Além do treinamento e da disponibilização do modelo, a solução contempla etapas importantes do ciclo de vida de MLOps, como preparação e transformação dos dados, empacotamento com <code>inference.py</code>, validação de entrada <code>text/csv</code>, implantação de endpoints e remoção automatizada de recursos em nuvem.</p>

<p align="justify">A arquitetura também favorece a evolução independente dos componentes, permitindo incorporar novas estratégias de treinamento, métricas de avaliação, mecanismos de monitoramento e políticas de implantação sem comprometer a organização central do projeto.</p>
```
:::
