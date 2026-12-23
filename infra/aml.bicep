// Week-6 Azure resources: Azure Machine Learning for DQN training and hyperparameter sweeps.
//   - workspace with the storage account, Key Vault and Application Insights it requires
//   - a low-priority CPU cluster that scales to zero (an MLP this small gains nothing from a GPU)
//
// Deploy (see infra/README.md, "Azure ML"):
//   az deployment group create -g rg-nba-clutch -f infra/aml.bicep
// Idle cost: a few cents of storage a month. Compute is billed per minute, only while jobs run.

@description('Azure region. Must be one your subscription allows (see infra/README.md).')
param location string = resourceGroup().location

@description('Short lowercase prefix used in resource names.')
@maxLength(10)
param prefix string = 'nbaclutch'

@description('VM size of each node. 8 vCPUs run one training job at about laptop speed.')
param vmSize string = 'Standard_D8s_v3'

@description('Most nodes the cluster may start. Each runs one trial; mind the subscription quota.')
param maxNodes int = 4

@description('LowPriority is about 80% cheaper but can be preempted; use Dedicated without that quota.')
@allowed(['LowPriority', 'Dedicated'])
param vmPriority string = 'LowPriority'

var suffix = uniqueString(resourceGroup().id)

// The workspace needs its own account: Azure ML does not support a hierarchical namespace (ADLS Gen2),
// which the week-1 account has.
resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: toLower('stml${prefix}${take(suffix, 6)}')
  location: location
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
  properties: {
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
  }
}

resource kv 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: toLower('kvml-${prefix}-${take(suffix, 6)}')
  location: location
  properties: {
    tenantId: subscription().tenantId
    sku: { family: 'A', name: 'standard' }
    enableRbacAuthorization: true
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
  }
}

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'log-${prefix}-ml-${take(suffix, 6)}'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

resource insights 'Microsoft.Insights/components@2020-02-02' = {
  name: 'appi-${prefix}-ml'
  location: location
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: logs.id
  }
}

resource workspace 'Microsoft.MachineLearningServices/workspaces@2024-04-01' = {
  name: 'mlw-${prefix}'
  location: location
  identity: { type: 'SystemAssigned' }
  sku: { name: 'Basic', tier: 'Basic' }
  properties: {
    friendlyName: 'NBA clutch strategy'
    storageAccount: storage.id
    keyVault: kv.id
    applicationInsights: insights.id
    publicNetworkAccess: 'Enabled'
  }
}

resource cluster 'Microsoft.MachineLearningServices/workspaces/computes@2024-04-01' = {
  parent: workspace
  name: 'cpu-cluster'
  location: location
  properties: {
    computeType: 'AmlCompute'
    properties: {
      vmSize: vmSize
      vmPriority: vmPriority
      scaleSettings: {
        minNodeCount: 0
        maxNodeCount: maxNodes
        nodeIdleTimeBeforeScaleDown: 'PT2M'
      }
    }
  }
}

output workspace string = workspace.name
output cluster string = cluster.name
