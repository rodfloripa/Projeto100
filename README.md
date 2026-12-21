# Pipeline MLOps no AWS SageMaker com SOLID e Configurações Prontas para Produção

## 1. Objetivo

<p align="justify">Desenvolvimento de um pipeline de aprendizado de máquina robusto para o conjunto de dados do Titanic, utilizando princípios de Programação Orientada a Objetos (OOP), SOLID e padrões de projeto profissionais, implementados por meio do SDK Python do AWS SageMaker. O projeto também incorpora gerenciamento centralizado e rigoroso de configurações com Pydantic e YAML, seguindo boas práticas de engenharia de software e ciência de dados orientadas à produção.</p>

## 2. Padrões Arquiteturais e de Projeto

<p align="justify">O projeto é modularizado em componentes distintos para garantir responsabilidade única, manutenibilidade, reutilização de código e separação de preocupações. A arquitetura segue princípios de Programação Orientada a Objetos (OOP) e SOLID, organizando as etapas de processamento, treinamento, inferência e orquestração em módulos independentes.</p>

<p align="justify">1. <strong>Config Management Pattern (<code>src/config_loader.py</code>):</strong> Centraliza parâmetros, caminhos de dados e hiperparâmetros em arquivos YAML estruturados (<code>config/config.yaml</code>), aplicando validação estrita e tipagem em tempo de execução via Pydantic (<em>Fail Fast</em>).</p>

<p align="justify">2. <strong>Transform Pattern (<code>src/preprocessing.py</code>):</strong> Isola a engenharia de atributos, a imputação de valores ausentes e a preparação dos dados em uma classe transformadora reutilizável, garantindo consistência entre as etapas de treinamento e inferência.</p>

<p align="justify">3. <strong>Reproducible Model Pattern (<code>src/train.py</code>):</strong> Encapsula o treinamento do modelo XGBoost com sementes aleatórias fixas e hiperparâmetros obtidos diretamente do arquivo de configuração, favorecendo resultados determinísticos e reprodutíveis.</p>

<p align="justify">4. <strong>Explainable Predictions Pattern (<code>src/inference.py</code>):</strong> Implementa os componentes responsáveis pela inferência e pela explicabilidade das previsões por meio do SHAP, permitindo interpretar a contribuição das variáveis para os resultados produzidos pelo modelo.</p>

<p align="justify">5. <strong>Workflow Pipeline &amp; Versioning (<code>orchestrator.py</code>):</strong> Orquestra a execução de ponta a ponta, integrando pré-processamento, treinamento, avaliação e registro do modelo no AWS SageMaker Model Registry, proporcionando organização e rastreabilidade ao ciclo de vida do modelo.</p>

## 3. Estrutura Completa do Projeto

<p align="justify">A estrutura de diretórios foi organizada para separar configurações, dados, processamento, treinamento, inferência e orquestração. Essa divisão facilita a manutenção, os testes individuais e a evolução independente dos componentes.</p>

```text
Titanic/
├── config/
│   └── config.yaml          # Poucos parametros
├── data/
│   └── titanic.csv          # Base de dados bruta do Titanic
├── src/
│   ├── __init__.py
│   ├── config_loader.py     # Análise e validação estrita de configurações (Pydantic)
│   ├── preprocessing.py     # Etapa 1: Limpeza, imputação e transformação dos dados
│   ├── train.py             # Etapa 2: Treinamento reprodutível do modelo (XGBoost)
│   ├── inference.py         # Etapa 3: Inferência e explicabilidade (SHAP)
│   ├── setup_role.py        # Automatização e injeção de políticas de acesso e papéis
│   ├── test_endpoint.py     # Script de validação e teste de inferência da interface
│   └── destroy_aws.py       # Limpeza e remoção segura de recursos na nuvem
├── deploy_endpoint.py       # Script principal de implantação do modelo no SageMaker
├── Makefile                 # Automação de comandos (setup, deploy, destroy, clean)
├── orchestrator.py          # Orquestração principal do pipeline
├── requirements.txt         # Dependências do projeto
|── config.yaml              # Hiperparâmetros, parâmetros de dados e caminhos (YAML)
└── README.md                # Documentação do projeto
```

## 4. Comandos Rápidos de Automação (Makefile)

<p align="justify">O projeto utiliza um Makefile como orquestrador das principais operações, simplificando a preparação do ambiente, a execução do pipeline, a implantação e a limpeza dos recursos na nuvem.</p>

| Comando | Descrição |
|---|---|
| `make install` | Cria o ambiente virtual Python (`.venv`) e instala as dependências definidas em `requirements.txt`. |
| `make setup-role` | Verifica e atualiza o papel de execução e suas permissões de acordo com a configuração. |
| `make run-pipeline` | Executa o pipeline completo, incluindo pré-processamento, treinamento e registro do modelo. |
| `make deploy-endpoint` | Executa a implantação do modelo no AWS SageMaker, conforme as regras definidas no projeto. |
| `make test-api` | Envia dados de teste ao endpoint ativo e apresenta a resposta da inferência. |
| `make destroy` | Remove os recursos provisionados na AWS, incluindo endpoint, configuração e modelo, conforme a implementação. |
| `make clean` | Executa a limpeza dos recursos na AWS e remove o ambiente virtual e os artefatos locais. |

## 5. Guia Passo a Passo de Instalação e Execução

### 5.1. Pré-requisitos

<p align="justify">Antes de iniciar a execução, é necessário possuir um ambiente Ubuntu Linux com Python 3.11 instalado, uma conta ativa na AWS com permissões para utilizar os serviços de aprendizado de máquina, armazenamento e gerenciamento de identidades, além da AWS CLI instalada e configurada com credenciais válidas.</p>

```bash
python3.11 -m venv .venv
```

### 5.2. Instalação do Ambiente e Dependências

<p align="justify">Execute o comando abaixo para criar o ambiente virtual Python e instalar automaticamente todas as dependências necessárias ao funcionamento do projeto.</p>

```bash
make install
```

### 5.3. Execução do Pipeline MLOps

<p align="justify">Para executar o fluxo completo de processamento e treinamento, utilize o comando abaixo. A orquestração integra as etapas de preparação dos dados, treinamento reprodutível do XGBoost, avaliação e registro do modelo no AWS SageMaker Model Registry.</p>

```bash
make run-pipeline
```

### 5.4. Configuração de Permissões na AWS

<p align="justify">Quando necessário, execute o comando abaixo para configurar o papel de execução e as permissões utilizadas pelo projeto na AWS.</p>

```bash
make setup-role
```

### 5.5. Implantação do Modelo

<p align="justify">Após a conclusão do treinamento e do registro do modelo, execute o comando de implantação, conforme as regras e os recursos definidos no projeto.</p>

```bash
make deploy-endpoint
```

### 5.6. Teste da API de Inferência

<p align="justify">Após a conclusão da implantação, execute o comando abaixo para enviar dados de teste ao endpoint e verificar o funcionamento da inferência em tempo real.</p>

```bash
make test-api
```

### 5.7. Limpeza dos Recursos na AWS

<p align="justify">Ao finalizar os testes, execute o comando de destruição para remover os recursos provisionados na nuvem, evitando cobranças desnecessárias pela manutenção de endpoints e outros componentes ativos.</p>

```bash
make destroy
```

<p align="justify">O comando <code>make clean</code> também pode ser utilizado quando houver necessidade de executar a limpeza dos recursos na AWS e remover os artefatos locais, incluindo o ambiente virtual Python.</p>

```bash
make clean
```

## 6. Boas Práticas de Configuração e Engenharia

### 6.1. Separação de Responsabilidades

<p align="justify">Nenhum caminho de arquivo, região da AWS, nome de bucket ou hiperparâmetro precisa ficar definido diretamente nos scripts Python. Os parâmetros operacionais são centralizados no arquivo YAML, reduzindo o acoplamento e facilitando a manutenção.</p>

### 6.2. Validação Antecipada

<p align="justify">O módulo de carregamento de configurações utiliza Pydantic para validar a estrutura e os tipos dos parâmetros antes da execução das operações na nuvem. Dessa maneira, inconsistências podem ser identificadas antes da alocação de instâncias e da criação de recursos potencialmente geradores de custos.</p>

### 6.3. Reprodutibilidade do Treinamento

<p align="justify">A utilização de sementes aleatórias fixas, hiperparâmetros centralizados e dependências declaradas contribui para a reprodução dos experimentos e para a consistência dos resultados obtidos durante o treinamento do modelo XGBoost.</p>

### 6.4. Engenharia de Atributos Reutilizável

<p align="justify">O isolamento das operações de limpeza, imputação de valores ausentes e transformação dos dados em uma classe específica permite reutilizar a mesma lógica de preparação, reduzindo divergências entre os dados utilizados no treinamento e aqueles recebidos durante a inferência.</p>

### 6.5. Explicabilidade das Previsões

<p align="justify">A integração com SHAP permite analisar a contribuição das variáveis utilizadas pelo modelo nas previsões produzidas. Essa abordagem amplia a transparência do sistema e facilita a interpretação dos resultados, contribuindo para a auditoria e a validação das decisões do modelo.</p>

### 6.6. Versionamento e Rastreabilidade

<p align="justify">O AWS SageMaker Model Registry permite organizar e versionar os modelos treinados, mantendo um histórico das versões registradas e oferecendo uma estrutura para governança, avaliação e gerenciamento do ciclo de vida dos modelos.</p>

### 6.7. Segurança e Controle de Custos

<p align="justify">A automatização do gerenciamento de permissões e da exclusão dos recursos provisionados contribui para uma operação mais segura e controlada. A remoção dos endpoints após os testes reduz o risco de cobranças decorrentes de recursos computacionais mantidos sem necessidade.</p>

## 7. Considerações Finais

<p align="justify">O projeto demonstra a aplicação de práticas de engenharia de software ao desenvolvimento e à implantação de modelos de aprendizado de máquina na AWS. A combinação de arquitetura modular, princípios SOLID, validação de configurações com Pydantic, arquivos YAML e automação com Makefile proporciona uma estrutura organizada, reproduzível e preparada para evoluir em direção a ambientes de produção.</p>

<p align="justify">Além do treinamento e da disponibilização do modelo XGBoost, a solução contempla etapas importantes do ciclo de vida de MLOps, como preparação e transformação dos dados, treinamento reprodutível, explicabilidade das previsões com SHAP, versionamento no SageMaker Model Registry, implantação de endpoints e remoção automatizada de recursos em nuvem.</p>

<p align="justify">A arquitetura também favorece a evolução independente dos componentes, permitindo incorporar novas estratégias de treinamento, métricas de avaliação, mecanismos de monitoramento e políticas de implantação sem comprometer a organização central do projeto.</p>
