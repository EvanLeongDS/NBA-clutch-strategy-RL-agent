// Week-3 Azure resources: hosting for the Streamlit dashboard.
//   - Azure Container Registry (Basic) for the image
//   - Container Apps environment (consumption plan, scales to zero) + Log Analytics
//   - the dashboard Container App, pulling from the registry with a managed identity
//
// Deploy (see infra/README.md, "Dashboard"):
//   az deployment group create -g rg-nba-clutch -f infra/dashboard.bicep
// The first deployment runs a placeholder image; build the real one with `az acr build` and
// roll it out with `az containerapp update` (or the deploy-dashboard GitHub workflow).

@description('Azure region. Must be one your subscription allows (see infra/README.md).')
param location string = resourceGroup().location

@description('Short lowercase prefix used in resource names.')
@maxLength(10)
param prefix string = 'nbaclutch'

@description('Image to run. Leave the placeholder for the first deployment.')
param image string = 'mcr.microsoft.com/k8se/quickstart:latest'

@description('Port the container listens on: 8501 for the dashboard, 80 for the placeholder.')
param targetPort int = 80

var suffix = uniqueString(resourceGroup().id)
var acrName = toLower('acr${prefix}${take(suffix, 6)}')

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'log-${prefix}-${take(suffix, 6)}'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: acrName
  location: location
  sku: { name: 'Basic' }
  properties: { adminUserEnabled: false }
}

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'id-${prefix}-dashboard'
  location: location
}

// AcrPull for the app's identity
resource acrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, identity.id, 'acr-pull')
  scope: acr
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions',
      '7f951dda-4ed3-4680-a7ca-43fe172d538d')
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource env 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: 'cae-${prefix}'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: 'ca-${prefix}-dashboard'
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: { '${identity.id}': {} }
  }
  dependsOn: [acrPull]
  properties: {
    managedEnvironmentId: env.id
    configuration: {
      ingress: {
        external: true
        targetPort: targetPort
        transport: 'auto'        // HTTP/1.1 with websockets, which Streamlit needs
        allowInsecure: false
      }
      registries: [
        {
          server: acr.properties.loginServer
          identity: identity.id
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'dashboard'
          image: image
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
        }
      ]
      scale: {
        minReplicas: 0           // scale to zero when nobody is using it
        maxReplicas: 1           // one replica: Streamlit sessions live in memory
        rules: [
          {
            name: 'http'
            http: { metadata: { concurrentRequests: '30' } }
          }
        ]
      }
    }
  }
}

output acrName string = acr.name
output acrLoginServer string = acr.properties.loginServer
output containerApp string = app.name
output url string = 'https://${app.properties.configuration.ingress.fqdn}'
