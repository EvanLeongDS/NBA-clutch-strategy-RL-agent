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
