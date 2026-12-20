// Week-1 Azure resources for the NBA clutch project:
//   - Storage account (ADLS Gen2) with a "raw" container: the bronze landing zone
//   - PostgreSQL Flexible Server (Burstable B1ms) with database "clutch"
//   - Key Vault holding the database password
//
// Deploy (see infra/README.md):
//   az deployment group create -g rg-nba-clutch -f infra/main.bicep \
//     -p adminPassword=<strong-password> clientIp=<your-public-ip> principalId=<your-object-id>

@description('Azure region. Azure for Students limits some regions; eastus or westus2 usually work.')
param location string = resourceGroup().location

@description('Short lowercase prefix used in resource names.')
@maxLength(10)
param prefix string = 'nbaclutch'

@description('PostgreSQL administrator login.')
param adminLogin string = 'clutchadmin'

@secure()
@description('PostgreSQL administrator password.')
param adminPassword string

@description('Your public IP, allowed through the PostgreSQL firewall.')
param clientIp string

@description('Object id of the user who will upload data (az ad signed-in-user show --query id -o tsv).')
param principalId string

var suffix = uniqueString(resourceGroup().id)
var storageName = toLower('st${prefix}${take(suffix, 8)}')
var pgName = toLower('pg-${prefix}-${take(suffix, 6)}')
var kvName = toLower('kv-${prefix}-${take(suffix, 6)}')

// ---------------------------------------------------------------- storage
resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: storageName
  location: location
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
  properties: {
    isHnsEnabled: true            // ADLS Gen2: real folders
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false   // Entra ID (az login / managed identity) only
    accessTier: 'Hot'
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource rawContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: 'raw'
}

// Storage Blob Data Contributor for the uploading user
resource blobContributor 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, principalId, 'blob-data-contributor')
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions',
      'ba92f5b4-2d11-453d-a403-e96b0029c9fe')
    principalId: principalId
    principalType: 'User'
  }
}

// ---------------------------------------------------------------- postgres
resource pg 'Microsoft.DBforPostgreSQL/flexibleServers@2024-08-01' = {
  name: pgName
  location: location
  sku: {
    name: 'Standard_B1ms'
    tier: 'Burstable'
  }
  properties: {
    version: '16'
    administratorLogin: adminLogin
    administratorLoginPassword: adminPassword
    storage: { storageSizeGB: 32 }
    backup: {
      backupRetentionDays: 7
      geoRedundantBackup: 'Disabled'
    }
    highAvailability: { mode: 'Disabled' }
    network: { publicNetworkAccess: 'Enabled' }
  }
}

resource pgDb 'Microsoft.DBforPostgreSQL/flexibleServers/databases@2024-08-01' = {
  parent: pg
  name: 'clutch'
}

resource fwClient 'Microsoft.DBforPostgreSQL/flexibleServers/firewallRules@2024-08-01' = {
  parent: pg
  name: 'client-ip'
  properties: {
    startIpAddress: clientIp
    endIpAddress: clientIp
  }
}

// 0.0.0.0 = "allow Azure services": needed later by Container Apps / Azure ML
resource fwAzure 'Microsoft.DBforPostgreSQL/flexibleServers/firewallRules@2024-08-01' = {
  parent: pg
  name: 'allow-azure-services'
  properties: {
    startIpAddress: '0.0.0.0'
    endIpAddress: '0.0.0.0'
  }
}

// ---------------------------------------------------------------- key vault
resource kv 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: kvName
  location: location
  properties: {
    tenantId: subscription().tenantId
    sku: { family: 'A', name: 'standard' }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
  }
}

resource kvSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: kv
  name: 'pg-admin-password'
  properties: { value: adminPassword }
}

// Key Vault Secrets User for the same user, so they can read the password back
resource kvReader 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(kv.id, principalId, 'kv-secrets-user')
  scope: kv
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions',
      '4633458b-17de-408a-b874-0445c86b69e6')
    principalId: principalId
    principalType: 'User'
  }
}

output storageAccount string = storage.name
output postgresHost string = pg.properties.fullyQualifiedDomainName
output keyVault string = kv.name
output databaseUrl string = 'postgresql+psycopg://${adminLogin}:<password>@${pg.properties.fullyQualifiedDomainName}:5432/clutch?sslmode=require'
