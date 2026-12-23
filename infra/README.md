# Azure setup (week 1)

Creates a storage account (raw-data landing zone), a PostgreSQL Flexible Server and a Key Vault in one resource group. Everything else in the project runs fine against local Docker Postgres, so you only need this when you're ready to move the data to the cloud.

## One-time prerequisites

1. **Azure for Students** account (BU email, $100 credit, no card).
2. Install the Azure CLI: `winget install -e --id Microsoft.AzureCLI`, then open a new terminal.
3. `az login`
4. **Set a budget alert**: Portal → Cost Management → Budgets → $25 / $50 / $75.

## Deploy

```bash
az group create -n rg-nba-clutch -l westus

az deployment group create -g rg-nba-clutch -f infra/main.bicep \
  -p adminPassword='<a strong password>' \
     clientIp=$(curl -s https://api.ipify.org) \
     principalId=$(az ad signed-in-user show --query id -o tsv)
```

The outputs give the storage account name, the Postgres host and a `databaseUrl` template.

Azure for Students only allows a few regions per subscription (this one: `northcentralus`, `westus3`, `westus`, `denmarkeast`, `belgiumcentral`). The group above uses West US. To see your own list:

```bash
az policy assignment list --query "[].parameters.listOfAllowedLocations.value" -o tsv
```

A `RequestDisallowedByAzure` error means the region isn't on that list: `az group delete -n rg-nba-clutch`, then rerun both commands with an allowed region.

## Point the project at Azure

Put these in `.env` (git-ignored):

```
DATABASE_URL=postgresql+psycopg://clutchadmin:<password>@<postgresHost>:5432/clutch?sslmode=require
AZURE_STORAGE_ACCOUNT=<storageAccount>
```

Then:

```bash
pip install -e ".[azure]"
python -m clutch.ingest upload   # data/raw and data/processed -> Blob
python -m clutch.db load         # schema + tables + marts in Azure Postgres
python -m clutch.db summary
```

## Keeping costs down

- B1ms is free for 12 months on eligible new accounts, otherwise ~$15/month. Stop it when idle:
  `az postgres flexible-server stop -g rg-nba-clutch -n <server>` (Azure restarts a stopped server automatically after 7 days.)
- Storage for this project is a few hundred MB: cents per month.
- Tear everything down: `az group delete -n rg-nba-clutch`. The Bicep file rebuilds it in a few minutes.

## Dashboard (week 3)

`infra/dashboard.bicep` adds a container registry (Basic), a Container Apps environment on the consumption plan, and the dashboard app. The app scales to zero when nobody is using it, so you pay for the registry (about $5/month) and a little log storage. The dashboard reads only the files in `app/data/`: it needs no database, so the Postgres server can stay stopped.

### First deployment, from your laptop

```bash
# 1. registry + environment + app (runs a placeholder image on port 80)
az deployment group create -g rg-nba-clutch -f infra/dashboard.bicep
ACR=$(az deployment group show -g rg-nba-clutch -n dashboard --query properties.outputs.acrName.value -o tsv)
APP=$(az deployment group show -g rg-nba-clutch -n dashboard --query properties.outputs.containerApp.value -o tsv)

# 2. build the image in Azure (no local Docker needed) from app/
az acr build -r $ACR -t dashboard:v1 app

# 3. switch the app to it
az containerapp ingress update -g rg-nba-clutch -n $APP --target-port 8501
az containerapp update -g rg-nba-clutch -n $APP --image $ACR.azurecr.io/dashboard:v1
az containerapp show -g rg-nba-clutch -n $APP --query properties.configuration.ingress.fqdn -o tsv
```

The last command prints the public URL. The first request after an idle period takes a few seconds while a replica starts.

To refresh the numbers: rerun `python -m clutch.eval.compare` (it rewrites `app/data/`), then repeat steps 2 and 3 with a new tag.

### Optional: deploy from GitHub Actions

`.github/workflows/deploy-dashboard.yml` builds and rolls out the image on every push to `main` that touches `app/`, or on demand. It does nothing until you set it up. It signs in to Azure with OpenID Connect, so no password or key is stored in GitHub.

```bash
APP_ID=$(az ad app create --display-name gh-nba-clutch-deploy --query appId -o tsv)
az ad sp create --id $APP_ID
az ad app federated-credential create --id $APP_ID --parameters '{
  "name": "main", "issuer": "https://token.actions.githubusercontent.com",
  "subject": "repo:<github-user>/<repo>:ref:refs/heads/main",
  "audiences": ["api://AzureADTokenExchange"]}'
az role assignment create --assignee $APP_ID --role Contributor \
  --scope $(az group show -n rg-nba-clutch --query id -o tsv)
```

Then, in the GitHub repository settings:

- **Secrets:** `AZURE_CLIENT_ID` (the `APP_ID` above), `AZURE_TENANT_ID` (`az account show --query tenantId -o tsv`), `AZURE_SUBSCRIPTION_ID` (`az account show --query id -o tsv`).
- **Variables:** `AZURE_RESOURCE_GROUP` = `rg-nba-clutch`, `AZURE_ACR_NAME` = `$ACR`, `AZURE_CONTAINERAPP` = `$APP`, and `AZURE_DASHBOARD_ENABLED` = `true`.

University tenants often block students from creating app registrations. If `az ad app create` is refused, keep deploying from your laptop as above; nothing else depends on the workflow.

### Tear down

`az containerapp delete -g rg-nba-clutch -n $APP` stops all compute; `az acr delete -n $ACR` removes the registry charge.

## Azure ML (week 6)

`infra/aml.bicep` adds an Azure Machine Learning workspace and a low-priority CPU cluster that scales to zero. Training one network takes about 15 minutes on a laptop CPU, so the cloud is only worth it for sweeps, where it runs trials side by side. The network is a small MLP; a GPU would sit idle, so the cluster is CPU only.

```bash
az extension add -n ml
az deployment group create -g rg-nba-clutch -f infra/aml.bicep
az configure --defaults group=rg-nba-clutch workspace=mlw-nbaclutch

# environment and data (fitted parameters, real lineup pairs, answer key)
az ml environment create -f infra/aml/environment.yml
mkdir -p infra/aml/data
cp data/processed/{sim2_params_full.json,sides_full.npz,dqn_key.npz} infra/aml/data/
az ml data create -f infra/aml/data.yml

az ml job create -f infra/aml/train.yml --set inputs.seed=1     # one run
az ml job create -f infra/aml/sweep.yml                         # 24 trials, 4 at a time
```

Every run logs its settings, learning curve and scores against the exact solutions to MLflow (`unseen_regret_pp` is the metric the sweep minimizes). To register the best network and use it in the dashboard:

```bash
az ml job download -n <best-trial-name> -p best
MODEL=$(find best -name trial.pt)
az ml model create --name clutch-dqn --type custom_model --path $MODEL
cp $MODEL data/processed/dqn/dqn.pt
python -m clutch.eval.ladder && python -m clutch.eval.bundle    # validate it, then export to app/data/
```

- **Quota:** student subscriptions often start with none for low-priority nodes. If the cluster fails to start, request it (Portal → Quotas → Machine learning) or deploy with `-p vmPriority=Dedicated maxNodes=1`.
- **Cost:** nothing runs while idle (0 nodes). 24 trials of about 10 minutes on `Standard_D8s_v3` are about 4 node-hours. Check the current price for your region before starting.
- **Tear down:** `az ml workspace delete -n mlw-nbaclutch --all-resources --permanently-delete`.
