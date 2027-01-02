# Data Pilot

Aplicação local para explorar vendas em um painel interativo e consultar métricas em português.

## Arquitetura

- `data/sales.csv`: dados brutos. Se o arquivo não existir, o pré-processamento gera uma amostra sintética reproduzível.
- `src/preprocess.py`: valida as colunas, converte datas e números, normaliza status, remove duplicados e grava/lê `data_processed/sales_clean.csv` com `;` e decimal `,`.
- `src/metrics.py`: funções determinísticas para receita, pedidos, ticket médio, clientes, cancelamentos, receita por cliente e receita mensal.
- `src/llm.py`: agrega o contexto numérico determinístico e consulta o OpenRouter via SDK, com fallback HTTP por `requests`.
- `src/app.py`: painel Streamlit responsivo com filtros interativos, gráficos e assistente de vendas.
- `.streamlit/config.toml`: identidade visual, temas claro/escuro e opções da barra de ferramentas do Streamlit.
- `main.py`: executa o pré-processamento e confirma o arquivo resultante.

Receita, ticket médio, clientes únicos e unidades vendidas consideram pedidos concluídos. A taxa de cancelamento divide os pedidos cancelados pelo total de pedidos no recorte.

## Configuração e execução

Use Python 3.13.14 ou superior e instale o projeto:

```powershell
python -m pip install -e .
```

Copie `.env.example` para `.env` e configure sua chave do OpenRouter em `OPENROUTER_API_KEY`. O modelo padrão é `openrouter/free`; altere `OPENROUTER_MODEL` caso queira selecionar outro modelo compatível. Nunca compartilhe ou versione `.env`, outros arquivos `.env.*` ou `.streamlit/secrets.toml`; o `.gitignore` os exclui e mantém `.env.example` versionável.

Prepare os dados:

```powershell
python main.py
```

Inicie o aplicativo na raiz do repositório:

```powershell
streamlit run src/app.py
```

Abra `http://localhost:8501` no navegador. Se estiver executando por PowerShell com o ambiente local, também pode iniciar com:

```powershell
.\.venv\Scripts\streamlit.exe run src\app.py
```

## Painel e visualizações

- Os cartões mostram receita, pedidos concluídos, ticket médio, clientes únicos, receita média por cliente e cancelamentos.
- A barra lateral compacta apresenta as categorias em uma lista vertical de campos clicáveis; é possível escolher várias ao mesmo tempo e, sem seleção, todas são consideradas.
- **Receita por mês:** clique em uma barra para filtrar o painel pelo mês.
- **Receita por categoria:** clique nas barras para adicionar categorias à seleção; os indicadores somam os valores de todas as categorias escolhidas.
- **Distribuição dos pedidos:** clique em uma fatia para filtrar pelo status (concluído, pendente ou cancelado).
- O botão **Limpar filtros** remove os filtros dos gráficos e restaura a categoria.
- Filtros e métricas se refletem na conversa com a IA. Uma categoria mencionada explicitamente na pergunta tem prioridade sobre a selecionada no painel.

## Aparência e responsividade

O tema oferece modos claro e escuro, além da opção de seguir a aparência do sistema. Altere a preferência no menu do Streamlit no canto superior direito. A grade dos cartões e os gráficos se reorganizam conforme a largura da tela; em dispositivos móveis, a barra lateral pode ser recolhida.

## Assistente de IA

O assistente calcula e envia ao OpenRouter um contexto determinístico com as métricas disponíveis no filtro atual. Se o SDK `openrouter` não estiver instalado, usa HTTP via `requests`. Em caso de limite temporário do modelo (por exemplo, HTTP 429), perguntas comuns sobre receita, pedidos, clientes, produtos, ticket e cancelamentos podem receber uma resposta calculada localmente. Falhas de chave, rede e HTTP são comunicadas em português.

O histórico da conversa permanece enquanto a sessão da página estiver ativa, mesmo ao trocar filtros ou categorias. Use **Limpar conversa** para apagar o histórico; fechar ou recarregar a página encerra a sessão.

## Validação

- Execute `python main.py` para preparar os dados e confirmar `data_processed/sales_clean.csv`.
- Execute `python -m py_compile src\app.py src\llm.py` para verificar a sintaxe dos módulos do painel e da IA.
- A conversa com o modelo remoto exige uma chave válida e disponibilidade do modelo OpenRouter. Quando o provedor gratuito limita as solicitações, o app informa o limite e usa o fallback local para perguntas suportadas.
