variable "signing_key" {
  description = "Dedicated secret for the outbound spectator bridge. Protect state and plan files."
  sensitive   = true
  type        = string
  validation {
    condition     = can(regex("^[a-fA-F0-9]{64,128}$", var.signing_key))
    error_message = "Supply 32 to 64 random bytes encoded as hex."
  }
}

variable "location" {
  type    = string
  default = "canadaeast"
}
variable "app_name" {
  type    = string
  default = "splense-arctic-relay"
}

locals {
  tags = { project = "SP Lense", purpose = "read-only-observatory", managed_by = "Terraform" }
}

resource "azurerm_resource_group" "viewer" {
  name     = "rg-splense-observatory-free"
  location = "canadacentral"
  tags     = local.tags
}
resource "azurerm_service_plan" "viewer" {
  name                = "plan-splense-observatory-f1"
  resource_group_name = azurerm_resource_group.viewer.name
  location            = var.location
  os_type             = "Linux"
  sku_name            = "F1"
  tags                = local.tags
  lifecycle {
    postcondition {
      condition     = self.sku_name == "F1"
      error_message = "Only the free F1 SKU is allowed."
    }
  }
}
resource "azurerm_linux_web_app" "viewer" {
  name                                           = var.app_name
  resource_group_name                            = azurerm_resource_group.viewer.name
  location                                       = var.location
  service_plan_id                                = azurerm_service_plan.viewer.id
  https_only                                     = true
  client_affinity_enabled                        = false
  ftp_publish_basic_authentication_enabled       = false
  webdeploy_publish_basic_authentication_enabled = false
  tags                                           = local.tags
  site_config {
    always_on               = false
    ftps_state              = "Disabled"
    http2_enabled           = true
    minimum_tls_version     = "1.2"
    scm_minimum_tls_version = "1.2"
    app_command_line        = "node server.mjs --container"
    application_stack { node_version = "24-lts" }
  }
  app_settings = {
    OBS_PUSH_TOKEN                 = var.signing_key
    OBS_STATE_DIR                  = "/home/data/observatory"
    SCM_DO_BUILD_DURING_DEPLOYMENT = "false"
    WEBSITE_RUN_FROM_PACKAGE       = "1"
    NODE_ENV                       = "production"
  }
}
output "origin" {
  value = "https://${azurerm_linux_web_app.viewer.default_hostname}"
}
